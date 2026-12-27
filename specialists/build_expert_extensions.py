"""Build pinned expert CUDA extensions offline in a separate environment.

The explicit plan binds source locks, compiler, exact compatibility edits and a
finite deadline. Original sources and accepted environments are never modified.
This prepares code only: it does not train or execute a model forward.
"""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time

from agent_video_bench.process import offline_command
from expert_adapter import digest, file_hash, write


def relative_path(value):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError('Build inputs must remain in the private build tree')
    return path


def copy_source(source, destination, expected_lock):
    source = Path(source)
    lock_path = source / 'source-lock.json'
    if file_hash(lock_path) != expected_lock:
        raise ValueError('Original expert source lock changed')
    lock = json.loads(lock_path.read_text())
    for name, row in lock['files'].items():
        relative = relative_path(name)
        path = source / relative
        if any(p.is_symlink() for p in [path, *path.parents]) or file_hash(path) != row['sha256']:
            raise ValueError('Original expert source file changed')
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with path.open('rb') as reader, target.open('xb') as writer:
            shutil.copyfileobj(reader, writer)
    return {'commit': lock['commit'], 'source_lock_sha256': expected_lock, 'files': lock['files']}


def extract_headers(asset, output):
    archive = Path(asset['path'])
    if archive.is_symlink() or file_hash(archive) != asset['sha256']:
        raise ValueError('Pinned header archive changed')
    total, files = 0, {}
    with tarfile.open(archive, 'r:gz') as source:
        for member in source:
            path = PurePosixPath(member.name)
            if (path.is_absolute() or '..' in path.parts or '\\' in member.name
                    or not path.parts or path.parts[0] != asset['prefix']):
                raise ValueError('Unsafe header archive path')
            if member.isdir():
                continue
            if not member.isfile() or member.size < 0 or len(path.parts) < 2:
                raise ValueError('Unsupported header archive member')
            total += member.size
            if total > asset['maximum_output_bytes']:
                raise ValueError('Header archive exceeds the frozen byte allowance')
            relative = '/'.join(path.parts[1:])
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as reader, target.open('xb') as writer:
                shutil.copyfileobj(reader, writer)
            if target.stat().st_size != member.size:
                raise ValueError('Incomplete header archive member')
            files[relative] = {'sha256': file_hash(target), 'bytes': member.size}
    return {'archive_sha256': asset['sha256'], 'files': files, 'bytes': total}


def patch_file(root, spec):
    path = root / relative_path(spec['file'])
    if path.is_symlink() or file_hash(path) != spec['original_sha256']:
        raise ValueError('Compatibility patch does not match the reviewed source')
    content = path.read_text()
    for change in spec['replacements']:
        if (not change['old'] or type(change['count']) is not int or change['count'] < 1
                or content.count(change['old']) != change['count']):
            raise ValueError('Compatibility patch occurrence count differs')
        content = content.replace(change['old'], change['new'])
    path.write_text(content)
    return {**spec, 'patched_sha256': file_hash(path)}


def build(plan, output):
    output = Path(output).absolute()
    environment = Path(plan['environment']).absolute()
    compiler = Path(plan['cuda_root']).absolute()
    if (plan.get('schema') != 'avb.expert-extension-build.v1' or output.exists()
            or not plan.get('unaccepted_environment') or plan['maximum_jobs'] not in range(1, 9)
            or plan['cuda_arch'] != '8.9' or time.time() >= plan['deadline_epoch']):
        raise ValueError('Explicit finite L40S build plan and a fresh output root required')
    if any(p.is_symlink() for p in [output, *output.parents, environment, compiler]):
        raise ValueError('Private build paths must not follow symlinks')
    if environment == output or environment in output.parents or output in environment.parents:
        raise ValueError('Environment and build roots must be distinct')
    compiler_receipt = compiler / 'preparation-result.json'
    if file_hash(compiler_receipt) != plan['compiler_receipt_sha256']:
        raise ValueError('Private compiler receipt changed')
    for name, row in json.loads(compiler_receipt.read_text())['files'].items():
        if file_hash(compiler / name) != row['sha256']:
            raise ValueError('Private compiler component changed')
    if shutil.disk_usage(output.parent).free < plan['reserve_free_bytes'] + plan['maximum_build_bytes']:
        raise ValueError('Insufficient capacity for private compiler outputs')
    output.mkdir(mode=0o700)
    identity = {'plan_sha256': digest(plan), 'builder_sha256': file_hash(__file__)}
    write(output / 'intent.json', {'identity': identity, 'started_epoch': time.time(),
                                 'new_model_requests': 0, 'gpu_forwards': 0})
    sources = {}
    for name, spec in plan['sources'].items():
        sources[name] = copy_source(spec['path'], output / relative_path(spec['destination']), spec['lock_sha256'])
    header = plan['headers']
    headers = extract_headers(header, output / relative_path(header['destination']))
    patches = [patch_file(output, spec) for spec in plan['patches']]
    write(output / 'source-preparation.json', {'sources': sources, 'headers': headers, 'patches': patches})
    python = environment / 'bin/python'
    variables = [f'CUDA_HOME={compiler}', f'PATH={compiler}/bin:{environment}/bin:/usr/bin:/bin',
                 f'MAX_JOBS={plan["maximum_jobs"]}', 'TORCH_CUDA_ARCH_LIST=8.9',
                 'PIP_NO_INDEX=1', 'PIP_CONFIG_FILE=/dev/null', 'PIP_DISABLE_PIP_VERSION_CHECK=1',
                 'PYTHONNOUSERSITE=1', 'HOME=/tmp/avb-build-home']
    for variable in ('CC', 'CXX'):
        spec = plan['host_compilers'][variable]
        path = Path(spec['path'])
        if path.is_symlink() or file_hash(path) != spec['sha256']:
            raise ValueError('Pinned host compiler changed')
        variables.append(variable + '=' + str(path))
    includes = [Path(path) for path in plan['cuda_include_directories']]
    if any(not path.is_dir() or not path.is_relative_to(environment) for path in includes):
        raise ValueError('CUDA library headers must belong to the pinned Python environment')
    variables.append('CPATH=' + ':'.join(map(str, includes)))
    wheels = output / 'wheels'
    wheels.mkdir()
    results = {}
    for component in plan['components']:
        name = component['name']
        relative_path(name)
        timeout = min(component['maximum_seconds'], plan['deadline_epoch'] - time.time())
        if timeout <= 0:
            results[name] = {'state': 'deadline_before_build'}
            break
        directory = output / relative_path(component['directory'])
        previous_wheels = set(wheels.glob('*.whl'))
        command = ['/usr/bin/env', *variables, str(python), '-m', 'pip', 'wheel', '--no-deps',
                   '--no-build-isolation', '--no-index', '--no-cache-dir', '--no-clean',
                   '--wheel-dir', str(wheels), '--verbose', str(directory)]
        write(output / (name + '-intent.json'), {'identity': identity, 'command': command,
                                               'started_epoch': time.time()})
        result = offline_command(command, cwd=directory, log=output / (name + '-build.log'), timeout=timeout,
                                 read_only=[compiler], writable=[output, environment], devices='host')
        if not result['returncode']:
            created = set(wheels.glob('*.whl')) - previous_wheels
            if len(created) != 1:
                raise ValueError('Each reviewed component must produce exactly one immutable wheel')
            wheel = created.pop()
            install_command = ['/usr/bin/env', *variables, str(python), '-m', 'pip', 'install',
                               '--no-deps', '--no-index', str(wheel)]
            installed = offline_command(install_command, cwd=output, log=output / (name + '-install.log'),
                timeout=max(1, min(120, plan['deadline_epoch'] - time.time())),
                read_only=[compiler], writable=[output, environment], devices='host')
            result.update(install=installed, wheel={'name': wheel.name, 'sha256': file_hash(wheel),
                                                   'bytes': wheel.stat().st_size})
            result['returncode'] = installed['returncode']
        results[name] = result
        write(output / (name + '-result.json'), result)
        if result['returncode']:
            break
    result = {'schema': 'avb.expert-extension-build-receipt.v1', 'identity': identity,
              'components': results, 'complete': len(results) == len(plan['components']) and
              all(row.get('returncode') == 0 for row in results.values()), 'ended_epoch': time.time(),
              'new_model_requests': 0, 'gpu_forwards': 0, 'inference_accepted': False,
              'original_sources_modified': False}
    write(output / 'result.json', result)
    return result


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = build(json.loads(Path(args.plan).read_text()), args.output)
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result['complete'] else 2)
