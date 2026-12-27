"""Long-video file inventories retain a finite, strict JSON reader."""
from pathlib import Path
import tempfile
import unittest

from agent_video_bench.common import (ARTIFACT_JSON_MAX_BYTES, Invalid, load_artifact_json,
                                      load_json, write_json)


class ArtifactMetadataTests(unittest.TestCase):
    def test_large_inventory_and_strict_bounds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sha = 'a' * 64
            files = {f'trials/{sha}/code-executions/{sha}/steps/{i:06d}/request.json':
                     {'sha256': sha, 'bytes': i} for i in range(70000)}
            path = root / 'backup-manifest.json'
            write_json(path, {'files': files}, immutable=True)
            self.assertGreater(path.stat().st_size, 16_000_000)
            with self.assertRaisesRegex(Invalid, 'oversized'):
                load_json(path)
            self.assertEqual(load_artifact_json(path)['files'], files)
            oversized = root / 'oversized.json'
            with oversized.open('wb') as stream:
                stream.truncate(ARTIFACT_JSON_MAX_BYTES + 1)
            with self.assertRaisesRegex(Invalid, 'oversized'):
                load_artifact_json(oversized)
            for value in ['{"files":{},"files":{}}', '{"bytes":NaN}', '{"files":']:
                invalid = root / 'invalid.json'
                invalid.write_text(value)
                with self.assertRaises(Invalid):
                    load_artifact_json(invalid)
