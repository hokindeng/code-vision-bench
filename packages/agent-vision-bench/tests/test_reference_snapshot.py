"""Original input dependencies remain mandatory, with a complete real restore."""
import copy
from pathlib import Path
import tempfile
import time
import unittest

from agent_video_bench.common import Invalid, digest, file_hash, tree_manifest
from agent_video_bench.reference_snapshot import prepare, restore_payload, verify_archive, verify_payload
from agent_video_bench.snapshot import restore


class ReferenceSnapshotTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'original'
        (self.source / 'unit/input/frames').mkdir(parents=True)
        self.frame = self.source / 'unit/input/frames/000001.png'
        self.frame.write_bytes(b'exact original opaque input bytes')
        (self.source / 'unit/prediction.json').write_text('{"count": 3}\n')
        self.dependencies = {'schema': 'avb.verified-input-dependencies.v1',
            'sources': {'original': {'source_receipt_sha256': digest('original input fixture'),
                                    'second_device_verification_sha256': digest('independent fixture copy')}},
            'objects': {file_hash(self.frame): {'bytes': self.frame.stat().st_size, 'source': 'original'}}}

    def packed(self):
        output = self.root / 'backup'
        receipt = prepare(self.source, ['unit'], output, self.dependencies,
            identity=digest('sealed fixture'), maximum_bytes=1_000_000, reserve_bytes=0, deadline=time.time()+60)
        recovered = self.root / 'received'
        restore(output / 'archive/evidence.tar.gz', receipt['archive'], recovered)
        return receipt, recovered

    def test_archive_omits_only_identical_input_bytes_and_restores_every_file(self):
        receipt, recovered = self.packed()
        self.assertEqual(receipt['complete_files'], 2)
        self.assertEqual(receipt['referenced_files'], 1)
        self.assertFalse((recovered / 'unit/input/frames/000001.png').exists())
        streamed = verify_archive(self.root / 'backup/archive/evidence.tar.gz', receipt, self.dependencies)
        self.assertTrue(streamed['all_original_bytes_accounted'])
        self.assertEqual(streamed['verified_reference_files'], 1)
        verified = verify_payload(recovered, receipt, self.dependencies)
        self.assertTrue(verified['all_original_bytes_accounted'])
        restored = self.root / 'complete'
        result = restore_payload(recovered, receipt, self.dependencies, self.source, restored)
        self.assertEqual(result['hardlinks_created'], 0)
        self.assertEqual(tree_manifest(restored), tree_manifest(self.source))

    def test_missing_dependency_or_changed_payload_never_passes(self):
        receipt, recovered = self.packed()
        changed = copy.deepcopy(self.dependencies)
        changed['sources']['original']['second_device_verification_sha256'] = digest('other copy')
        with self.assertRaises(Invalid):
            verify_payload(recovered, receipt, changed)
        external = self.root / 'empty'
        external.mkdir()
        with self.assertRaises(Invalid):
            restore_payload(recovered, receipt, self.dependencies, external, self.root / 'unrestorable')
        self.assertFalse((self.root / 'unrestorable').exists())
        (recovered / 'unit/prediction.json').write_text('changed')
        with self.assertRaises(Invalid):
            verify_payload(recovered, receipt, self.dependencies)


if __name__ == '__main__':
    unittest.main()
