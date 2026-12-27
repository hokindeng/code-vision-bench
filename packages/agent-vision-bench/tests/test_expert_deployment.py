"""Regress real compiler preparation failures and prevent false load acceptance."""
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import time
import sys
import unittest
from unittest.mock import patch

from test_expert_adapters import module


class ExpertDeploymentChecks(unittest.TestCase):
    def test_offline_home_is_private_and_does_not_expose_host_accounts(self):
        from agent_video_bench.process import offline_command
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            code = ("from pathlib import Path; import pwd,os; "
                    "assert str(Path.home())=='/tmp/avb-user'; "
                    "assert len(pwd.getpwall())==1; assert pwd.getpwuid(os.getuid()).pw_name=='avb'; "
                    "assert not Path('/home/ubuntu/.ssh').exists(); "
                    "assert not Path('/home/ubuntu/.codex').exists(); "
                    "(Path.home()/'private-cache').write_text('bounded isolated cache')")
            result = offline_command([sys.executable, '-I', '-c', code], cwd=root, log=root / 'execution.log',
                                     timeout=10, devices='minimal', read_only=[Path(sys.prefix)], writable=[root])
            self.assertEqual(result['returncode'], 0, (root / 'execution.log').read_text())

    def test_private_cuda_handles_forward_link_references_but_rejects_cycles_and_escape(self):
        helper, compiler = module('expert_adapter'), module('prepare_cuda_toolchain')
        for mode in ['valid', 'cycle', 'escape']:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); archive = root / 'compiler.tar.xz'
                with tarfile.open(archive, 'w:xz') as stream:
                    for name in ['bin/nvcc', 'include/cuda_runtime.h', 'nvvm/libdevice/libdevice.10.bc', 'lib/libnvvm.so.4.0.0']:
                        entry = tarfile.TarInfo('component/' + name); entry.size = 4
                        stream.addfile(entry, io.BytesIO(b'test'))
                    for name, target in [('libnvvm.so', 'libnvvm.so.4'),
                                         ('libnvvm.so.4', 'libnvvm.so.4.0.0' if mode == 'valid' else
                                          'libnvvm.so' if mode == 'cycle' else '../../outside')]:
                        entry = tarfile.TarInfo('component/lib/' + name)
                        entry.type = tarfile.SYMTYPE; entry.linkname = target; stream.addfile(entry)
                plan = {'schema': 'avb.cuda-toolchain.v1', 'archives': [{'name': 'compiler', 'path': str(archive),
                         'sha256': helper.file_hash(archive)}], 'reserve_free_bytes': 1,
                        'maximum_output_bytes': 4096, 'deadline_epoch': time.time() + 10}
                if mode == 'valid':
                    result = compiler.prepare(plan, root / 'output')
                    self.assertEqual((root / 'output/lib/libnvvm.so').read_bytes(), b'test')
                    self.assertEqual(result['gpu_forwards'], 0)
                else:
                    with self.assertRaises(ValueError):
                        compiler.prepare(plan, root / 'output')
                    self.assertFalse((root / 'output/preparation-result.json').exists())

    def test_exact_compatibility_patch_rejects_changed_upstream_without_editing_it(self):
        builder, helper = module('build_expert_extensions'), module('expert_adapter')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); path = root / 'kernel.cu'; path.write_text('value.type(); value.type();')
            spec = {'file': path.name, 'original_sha256': helper.file_hash(path),
                    'replacements': [{'old': 'value.type()', 'new': 'value.scalar_type()', 'count': 1}]}
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'occurrence'):
                builder.patch_file(root, spec)
            self.assertEqual(path.read_bytes(), original)
            spec['replacements'][0]['count'] = 2
            builder.patch_file(root, spec)
            with self.assertRaisesRegex(ValueError, 'reviewed source'):
                builder.patch_file(root, spec)

    def test_same_package_versions_do_not_hide_changed_compiled_binary(self):
        helper = module('expert_adapter')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root / 'source'; source.mkdir()
            (source / 'model.py').write_text('x = 1\n'); weights = root / 'weight'; weights.write_bytes(b'weight')
            (source / 'source-lock.json').write_text(json.dumps({'commit': 'fixed', 'files': {
                'model.py': {'sha256': helper.file_hash(source / 'model.py')}}}))
            env = root / 'env'; env.mkdir(); (env / 'kernel.so').write_bytes(b'original')
            manifest = root / 'environment-artifacts.json'
            manifest.write_text(json.dumps({'files': {'kernel.so': {'sha256': helper.file_hash(env / 'kernel.so')}}}))
            protocol = {'environment_artifacts_sha256': helper.file_hash(manifest)}
            (root / 'protocol.json').write_text(json.dumps(protocol))
            identity = {'source_commit': 'fixed', 'weights_sha256': helper.file_hash(weights),
                        'environment_sha256': helper.digest({}), 'protocol_acceptance_sha256': helper.digest(protocol)}
            (root / 'expert-identity.json').write_text(json.dumps(identity))
            with patch.object(helper, 'environment', return_value={}), patch.object(helper.sys, 'prefix', str(env)):
                self.assertEqual(helper.verify_identity(root, source, weights), identity)
                (env / 'kernel.so').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'environment artifact'):
                    helper.verify_identity(root, source, weights)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'needs PyTorch')
    def test_load_only_guard_rejects_even_an_accidental_constructor_forward(self):
        import torch
        checker = module('accept_expert_loading')
        hook = torch.nn.modules.module.register_module_forward_pre_hook(checker.reject_forward)
        try:
            with self.assertRaisesRegex(RuntimeError, 'forbidden'):
                torch.nn.Linear(1, 1)(torch.ones(1))
        finally:
            hook.remove()


if __name__ == '__main__':
    unittest.main()
