"""Strict real checkpoint loading using exactly the production builders.

Run under offline_command with an explicit filesystem/device allowlist. Every
Module forward is rejected. Passing this check never qualifies an experiment.
"""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from expert_adapter import digest, file_hash, verify_identity, write


BUILDERS = {
    'referformer': ('run_referformer', 'build_model', 'referformer'),
    'mixformer2': ('run_mixformer2', 'build_tracker', 'mixformer2'),
    'diffmot': ('run_diffmot', 'build_models', 'diffmot'),
    'droid': ('run_droid', 'build_network', 'droid'),
    'ivac': ('run_ivac', 'build_model', 'ivac'),
    'cg-detr': ('run_cg_detr', 'build_models', 'cg-detr'),
}


def reject_forward(*_):
    raise RuntimeError('A model forward is forbidden during load-only preparation')


def accept(name, bundle, weights, output):
    import torch
    bundle, output = Path(bundle).absolute(), Path(output).absolute()
    if output.exists():
        raise ValueError('Collect the existing load attempt; do not overwrite it')
    module_name, builder_name, source_name = BUILDERS[name]
    output.mkdir(mode=0o700, parents=True)
    started = time.monotonic()
    identity = verify_identity(bundle, bundle / source_name, weights)
    intent = {'model': name, 'expert_identity_sha256': digest(identity),
              'checker_sha256': file_hash(__file__), 'started_epoch': time.time(),
              'new_model_requests': 0, 'gpu_forwards': 0, 'inference_accepted': False}
    write(output / 'intent.json', intent)
    context = SimpleNamespace(root=bundle, source=bundle / source_name, output=output,
                              sample={'id': 'load-only-no-video'}, before_forward=reject_forward,
                              after_forward=reject_forward)
    sys.path.insert(0, str(bundle))
    hook = torch.nn.modules.module.register_module_forward_pre_hook(reject_forward)
    result = {**intent, 'strict_loading_passed': False}
    try:
        if not torch.cuda.is_available():
            raise ValueError('Approved GPU device is unavailable')
        torch.cuda.reset_peak_memory_stats()
        loaded = getattr(importlib.import_module(module_name), builder_name)(context, str(weights))
        if name == 'mixformer2':
            networks = [loaded.network]
        elif name in {'referformer', 'droid'}:
            networks = [loaded[0]]
        elif name in {'diffmot', 'cg-detr'}:
            networks = list(loaded[:3])
        else:
            networks = [loaded]
        if not all(isinstance(model, torch.nn.Module) for model in networks):
            raise ValueError('The production builder did not return complete models')
        torch.cuda.synchronize()
        result.update(strict_loading_passed=True, networks=[{
            'class': type(model).__name__, 'parameters': sum(p.numel() for p in model.parameters()),
            'tensors': len(model.state_dict()), 'training': model.training,
            'all_parameters_cuda': all(p.is_cuda for p in model.parameters())} for model in networks],
            peak_reserved_bytes=torch.cuda.max_memory_reserved(), gpu_available=True)
        if any(row['training'] or not row['all_parameters_cuda'] for row in result['networks']):
            raise ValueError('Every complete loaded network must be in GPU evaluation mode')
    except Exception as error:
        result.update(strict_loading_passed=False, error_type=type(error).__name__, detail=str(error)[:8000])
        import traceback
        traceback.print_exc()
    finally:
        hook.remove()
        result['wall_seconds'] = time.monotonic() - started
        write(output / 'result.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=sorted(BUILDERS), required=True)
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = accept(args.model, args.bundle, args.weights, args.output)
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result['strict_loading_passed'] else 2)
