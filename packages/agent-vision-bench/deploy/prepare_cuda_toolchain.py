"""Merge verified NVIDIA redistributables into a private, versioned CUDA root.

Does not modify the system compiler, install a driver, run a model or train.
All package licenses and the complete extracted file inventory are retained.
"""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time

from expert_adapter import digest, file_hash, write


def prepare(plan, output):
    output = Path(output).absolute()
    if plan.get('schema') != 'avb.cuda-toolchain.v1' or output.exists():
        raise ValueError('Explicit plan and a new private compiler directory required')
    if any(p.is_symlink() for p in output.parents):
        raise ValueError('Compiler root must not follow symlinks')
    if shutil.disk_usage(output.parent).free < plan['reserve_free_bytes'] + plan['maximum_output_bytes']:
        raise ValueError('Private compiler would exceed the disk allowance')
    output.mkdir(mode=0o700)
    identity = {'plan_sha256': digest(plan), 'preparer_sha256': file_hash(__file__)}
    write(output / 'preparation-intent.json', {'identity': identity, 'started_epoch': time.time()})
    files, links, total = {}, {}, 0
    for asset in plan['archives']:
        path = Path(asset['path'])
        if path.is_symlink() or file_hash(path) != asset['sha256']:
            raise ValueError('Original CUDA redistributable changed')
        with tarfile.open(path, 'r:xz') as archive:
            for member in archive:
                original = PurePosixPath(member.name)
                if original.is_absolute() or '..' in original.parts or '\\' in member.name:
                    raise ValueError('Unsafe CUDA archive path')
                parts = original.parts[1:]
                if not parts or member.isdir():
                    continue
                name = '/'.join(parts)
                if parts[0].startswith(('LICENSE', 'EULA')):
                    name = 'licenses/' + asset['name'] + '/' + name
                target = output / name
                if time.time() >= plan['deadline_epoch']:
                    raise TimeoutError('Private compiler preparation window elapsed')
                if member.issym():
                    link = PurePosixPath(member.linkname)
                    destination = (target.parent / str(link)).resolve()
                    if link.is_absolute() or not destination.is_relative_to(output):
                        raise ValueError('CUDA archive link leaves the private compiler')
                    if name in files or (name in links and links[name] != member.linkname):
                        raise ValueError('Conflicting CUDA component symlink')
                    links[name] = member.linkname
                    continue
                if not member.isfile() or member.size < 0:
                    raise ValueError('CUDA archive contains an unsupported special file')
                total += member.size
                if total > plan['maximum_output_bytes']:
                    raise ValueError('CUDA archive exceeds the frozen byte allowance')
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source:
                    data = source.read(member.size + 1)
                if len(data) != member.size:
                    raise ValueError('Incomplete CUDA archive member')
                if target.exists():
                    if target.read_bytes() != data:
                        raise ValueError('Conflicting CUDA component file: ' + name)
                else:
                    with target.open('xb') as stream:
                        stream.write(data); stream.flush(); os.fsync(stream.fileno())
                    target.chmod(0o700 if member.mode & 0o111 else 0o600)
                files[name] = {'sha256': file_hash(target), 'bytes': member.size}
    # NVIDIA's libnvvm.so appears before libnvvm.so.4 in the published
    # archive. Resolve the finite link graph instead of assuming tar order.
    pending = dict(links)
    while pending:
        resolved = []
        for name, link in pending.items():
            target = output / name
            if target.exists() or target.is_symlink():
                raise ValueError('Conflicting CUDA component symlink')
            if any(p.is_symlink() for p in target.parents):
                raise ValueError('CUDA symlink parent must be a real directory')
            source = (target.parent / link).resolve()
            if not source.is_relative_to(output):
                raise ValueError('CUDA link graph leaves the private compiler')
            if source.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(link)
                resolved.append(name)
        if not resolved:
            raise ValueError('Unresolved or cyclic CUDA component symlink')
        for name in resolved:
            del pending[name]
    for name in ('bin/nvcc', 'include/cuda_runtime.h', 'nvvm/libdevice/libdevice.10.bc'):
        if not (output / name).is_file():
            raise ValueError('Private CUDA compiler is missing a required component')
    result = {'schema': 'avb.cuda-toolchain-receipt.v1', 'identity': identity, 'files': files,
              'links': links, 'extracted_bytes': total, 'system_compiler_modified': False,
              'new_model_requests': 0, 'gpu_forwards': 0}
    write(output / 'preparation-result.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = prepare(json.loads(Path(args.plan).read_text()), args.output)
    print(json.dumps({k:v for k,v in result.items() if k not in ('files', 'links')}, sort_keys=True))
