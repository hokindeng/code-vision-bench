"""The standalone scorer CLI must not require the Agent or ledger environment."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from code_vision.bench.common import digest, file_hash, load_json, write_json
from code_vision.bench.protocol_settings import settings_template


class StandaloneScorerCLI(unittest.TestCase):
    def test_actual_scorer_bundle_build_without_agent_dependencies(self):
        references = os.environ.get("AVB_REFERENCE_ROOT")
        if not references:
            self.skipTest("Set AVB_REFERENCE_ROOT to the verified numerical reference pack")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings = settings_template(["V08"])
            write_json(root / "settings.json", settings)
            write_json(root / "failure.json", {"V08": {"kind": "fixed-v1"}})
            write_json(
                root / "private/count.json",
                {
                    "schema": "avb.protocol-annotation.v1",
                    "task_id": "V08",
                    "protocol_sha256": digest(settings["protocols"]["V08"]),
                    "count": 9,
                },
            )
            write_json(
                root / "private/annotations.json",
                {
                    "schema": "avb.annotations.v1",
                    "samples": [
                        {
                            "sample_sha256": "1" * 64,
                            "files": {"count.json": file_hash(root / "private/count.json")},
                            "metadata": {"payload": "count.json"},
                        }
                    ],
                },
            )
            code = """import importlib.abc,sys
class NoAgentDependencies(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.startswith('code_vision.sandbox') or fullname.split('.')[0]=='inspect_ai':
   raise ModuleNotFoundError('Agent dependencies unavailable in standalone scorer')
sys.meta_path.insert(0,NoAgentDependencies())
from code_vision.bench.cli import main
raise SystemExit(main())
"""
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    code,
                    "scorer-build",
                    "--references",
                    references,
                    "--settings",
                    str(root / "settings.json"),
                    "--annotations",
                    str(root / "private/annotations.json"),
                    "--failure-policies",
                    str(root / "failure.json"),
                    "--output",
                    str(root / "scorer"),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            spec = load_json(root / "scorer/scorer.json")
            self.assertEqual(spec["contract"]["sample_sha256s"], ["1" * 64])
            self.assertEqual(set(spec["contract"]["protocol_settings"]["protocols"]), {"V08"})
            self.assertTrue((root / "scorer/scorer_entry.py").is_file())


if __name__ == "__main__":
    unittest.main()
