"""Materialize a complete, portable, immutable expert adapter from a plan.

All source files, auxiliary weights, tokenizers, binaries and configuration
belong to one reviewed manifest. Main model weights remain a separate read-only
input. No model is loaded and no execution authorization is created here.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

from agent_video_bench.common import tree_manifest
from build_expert_extensions import copy_source, patch_file, relative_path
from expert_adapter import digest, file_hash, write


def prepare(plan, output):
    output = Path(output).absolute()
    if (plan.get('schema') != 'avb.expert-adapter-preparation.v1' or output.exists()
            or any(p.is_symlink() for p in output.parents)):
        raise ValueError('Explicit adapter plan and a fresh real directory required')
    if shutil.disk_usage(output.parent).free < plan['reserve_free_bytes'] + plan['maximum_output_bytes']:
        raise ValueError('Insufficient space for the complete expert adapter')
    identity = plan['identity']
    if set(identity) != {'model_id', 'source_commit', 'environment_sha256', 'weights_sha256',
                         'protocol_acceptance_sha256'} or digest(plan['protocol']) != identity['protocol_acceptance_sha256']:
        raise ValueError('Expert identity and complete protocol must already be frozen')
    names, size = set(), 0
    for material in plan['materials']:
        name = relative_path(material['destination']).as_posix()
        if name in names or name in {'expert-identity.json', 'protocol.json', 'preparation-intent.json', 'bundle-files.json'}:
            raise ValueError('Duplicate or reserved adapter material path')
        names.add(name)
        path = Path(material['source'])
        if path.is_symlink() or not path.is_file() or file_hash(path) != material['sha256']:
            raise ValueError('Pinned adapter material changed')
        size += path.stat().st_size
    for source in plan['sources']:
        lock = Path(source['path']) / 'source-lock.json'
        if file_hash(lock) != source['lock_sha256']:
            raise ValueError('Pinned adapter source lock changed')
        document = json.loads(lock.read_text())
        size += sum((Path(source['path']) / relative_path(name)).stat().st_size for name in document['files'])
    if size > plan['maximum_output_bytes']:
        raise ValueError('Complete adapter exceeds its fixed disk allowance')
    output.mkdir(mode=0o700)
    write(output / 'preparation-intent.json', {'plan_sha256': digest(plan), 'preparer_sha256': file_hash(__file__),
                                            'started_epoch': time.time(), 'gpu_forwards': 0})
    for source in plan['sources']:
        destination = output / relative_path(source['destination'])
        copy_source(source['path'], destination, source['lock_sha256'])
        original = json.loads((Path(source['path']) / 'source-lock.json').read_text())
        patches = []
        for patch in source.get('compatibility_patches', []):
            name = relative_path(patch['file']).as_posix()
            if name not in original['files'] or original['files'][name]['sha256'] != patch['original_sha256']:
                raise ValueError('Compatibility patch is not bound to the original source lock')
            receipt = patch_file(destination, patch)
            entry = original['files'][name]
            entry['upstream_sha256'] = entry['sha256']
            if 'git_blob' in entry:
                entry['upstream_git_blob'] = entry.pop('git_blob')
            entry.update(sha256=receipt['patched_sha256'], bytes=(destination / name).stat().st_size)
            patches.append(receipt)
        if patches:
            original['compatibility_patches'] = patches
        for addition in source.get('additional_upstream_files', []):
            name = relative_path(addition['name']).as_posix()
            if name in original['files']:
                raise ValueError('Additional upstream file must not replace original source')
            original['files'][name] = addition['identity']
        write(destination / 'source-lock.json', original)
    for material in plan['materials']:
        target = output / relative_path(material['destination'])
        target.parent.mkdir(parents=True, exist_ok=True)
        with Path(material['source']).open('rb') as reader, target.open('xb') as writer:
            shutil.copyfileobj(reader, writer)
            writer.flush(); os.fsync(writer.fileno())
        if file_hash(target) != material['sha256']:
            raise ValueError('Adapter copy differs from its original material')
        target.chmod(0o700 if material.get('executable') else 0o600)
    for source in plan['sources']:
        directory = output / relative_path(source['destination'])
        lock = json.loads((directory / 'source-lock.json').read_text())
        for name, row in lock['files'].items():
            if file_hash(directory / relative_path(name)) != row['sha256']:
                raise ValueError('Prepared source, including auxiliary upstream files, differs')
    write(output / 'expert-identity.json', identity)
    write(output / 'protocol.json', plan['protocol'])
    files = tree_manifest(output)
    if sum(row['bytes'] for row in files.values()) > plan['maximum_output_bytes']:
        raise ValueError('Prepared complete bundle exceeds its fixed disk allowance')
    result = {'schema': 'avb.expert-adapter-files.v1', 'identity_sha256': digest(identity),
              'files': files, 'bytes': sum(row['bytes'] for row in files.values()),
              'gpu_forwards': 0, 'inference_accepted': False}
    write(output / 'bundle-files.json', result)
    return result


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = prepare(json.loads(Path(args.plan).read_text()), args.output)
    print(json.dumps({k:v for k,v in result.items() if k != 'files'}, sort_keys=True))
