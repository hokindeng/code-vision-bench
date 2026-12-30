"""Specialists run offline in a private home, and a changed binary is noticed."""

import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

from test_expert_adapters import module


class ExpertDeploymentChecks(unittest.TestCase):
    def test_offline_home_is_private_and_does_not_expose_host_accounts(self):
        from code_vision.bench.process import offline_command

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            code = (
                "from pathlib import Path; import pwd,os; "
                "assert str(Path.home())=='/tmp/avb-user'; "
                "assert len(pwd.getpwall())==1; assert pwd.getpwuid(os.getuid()).pw_name=='avb'; "
                "assert not Path('/home/ubuntu/.ssh').exists(); "
                "assert not Path('/home/ubuntu/.codex').exists(); "
                "(Path.home()/'private-cache').write_text('bounded isolated cache')"
            )
            result = offline_command(
                [sys.executable, "-I", "-c", code],
                cwd=root,
                log=root / "execution.log",
                timeout=10,
                devices="minimal",
                read_only=[Path(sys.prefix)],
                writable=[root],
            )
            self.assertEqual(result["returncode"], 0, (root / "execution.log").read_text())

    def test_same_package_versions_do_not_hide_changed_compiled_binary(self):
        helper = module("expert_adapter")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            (source / "model.py").write_text("x = 1\n")
            weights = root / "weight"
            weights.write_bytes(b"weight")
            (source / "source-lock.json").write_text(
                json.dumps(
                    {"commit": "fixed", "files": {"model.py": {"sha256": helper.file_hash(source / "model.py")}}}
                )
            )
            env = root / "env"
            env.mkdir()
            (env / "kernel.so").write_bytes(b"original")
            manifest = root / "environment-artifacts.json"
            manifest.write_text(json.dumps({"files": {"kernel.so": {"sha256": helper.file_hash(env / "kernel.so")}}}))
            protocol = {"environment_artifacts_sha256": helper.file_hash(manifest)}
            (root / "protocol.json").write_text(json.dumps(protocol))
            identity = {
                "source_commit": "fixed",
                "weights_sha256": helper.file_hash(weights),
                "environment_sha256": helper.digest({}),
                "protocol_acceptance_sha256": helper.digest(protocol),
            }
            (root / "expert-identity.json").write_text(json.dumps(identity))
            with patch.object(helper, "environment", return_value={}), patch.object(helper.sys, "prefix", str(env)):
                self.assertEqual(helper.verify_identity(root, source, weights), identity)
                (env / "kernel.so").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "environment artifact"):
                    helper.verify_identity(root, source, weights)


if __name__ == "__main__":
    unittest.main()
