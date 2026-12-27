from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from agent_video_bench.common import Invalid, LimitReached, NeedsReview, digest, load_json, write_json
from agent_video_bench import allocation
from agent_video_bench.provider import authentication_handle
from agent_video_bench.process import offline_command


ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "deploy" / (name + ".py"))
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


assets = module("prepare_real_assets")
tap = module("export_tapvid")
archive = module("extract_archive")
ref_davis = module("export_ref_davis")
lance_export = module("export_lance_videos")


class Response(io.BytesIO):
    def __init__(self, data, status=200, headers=None):
        super().__init__(data)
        self.status = status; self.headers = headers or {}; self.url = "https://example.org/asset"


class PreparationTests(unittest.TestCase):
    def test_repcount_standard_members_count_and_all_cycle_bounds_are_checked(self):
        standard = [{'name': 'video-1.mp4', 'count': '1', 'L1': '2', 'L2': '20', 'L3': ''}]
        rows = [{'source_name': 'video-1.mp4', 'count': 1, 'cycle_bounds_json': '[2,20]'}]
        lance_export.matching_annotations(rows, standard)
        for changed in ([rows[0], rows[0]], [{**rows[0], 'count': 2}],
                        [{**rows[0], 'cycle_bounds_json': '[2,19]'}],
                        [{**rows[0], 'source_name': 'another.mp4'}]):
            with self.assertRaises(ValueError):
                lance_export.matching_annotations(changed, standard)

    def test_ref_davis_four_annotators_keep_author_order_and_reject_missing_targets(self):
        sources = [{'bear': {'2': 'second ' + str(i), '1': 'first ' + str(i)}} for i in range(4)]
        result = ref_davis.align_expressions(sources, 'bear')
        self.assertEqual([result[str(i)]['obj_id'] for i in range(8)], ['1'] * 4 + ['2'] * 4)
        self.assertEqual([result[str(i)]['exp'] for i in range(4)], ['first ' + str(i) for i in range(4)])
        del sources[3]['bear']['2']
        with self.assertRaisesRegex(ValueError, 'never truncate'):
            ref_davis.align_expressions(sources, 'bear')

    def test_ref_davis_official_name_alias_and_duplicate_expression_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'expressions.txt'
            path.write_text('clasic-car 1 "The car in the foreground."\n')
            self.assertEqual(ref_davis.parse_expressions(path, 'utf-8'),
                             {'classic-car': {'1': 'The car in the foreground.'}})
            path.write_text('clasic-car 1 "One."\nclassic-car 1 "Two."\n')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                ref_davis.parse_expressions(path, 'utf-8')
            path.write_text('clasic-car 1 "One."\nclassic-car 1 "Two."\nbear 1 "The bear."\n')
            self.assertEqual(ref_davis.parse_expressions(path, 'utf-8', {'bear'}), {'bear': {'1': 'The bear.'}})
            path.write_bytes(b'paragliding-launch 3 \x91strings of a parachute"\n')
            self.assertEqual(ref_davis.parse_expressions(path, 'latin-1'),
                             {'paragliding-launch': {'3': 'strings of a parachute'}})
            path.write_bytes(b'paragliding-launch 3 "unfinished text\n')
            with self.assertRaisesRegex(ValueError, 'quoted text'):
                ref_davis.parse_expressions(path, 'latin-1')

    def test_complete_archive_reentry_and_unsafe_members(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); original = root / 'source.zip'
            with zipfile.ZipFile(original, 'w') as stream:
                stream.writestr('sequence/rgb/0001.png', b'known complete frame')
                stream.writestr('sequence/gt.txt', b'annotation kept in raw data only')
            plan = {'schema': 'avb.archive-extract.v1', 'format': 'zip', 'archive': str(original),
                    'archive_sha256': archive.sha(original), 'prefixes': ['sequence/'],
                    'maximum_files': 5, 'maximum_output_bytes': 1000, 'reserve_free_bytes': 1,
                    'deadline_epoch': time.time() + 60}
            first = archive.extract(plan, root / 'out')
            self.assertEqual(first['files'], 2)
            self.assertEqual(archive.extract(plan, root / 'out'), first)
            (root / 'out/sequence/rgb/0001.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                archive.extract(plan, root / 'out')
            with zipfile.ZipFile(root / 'unsafe.zip', 'w') as stream:
                stream.writestr('sequence/../../escape', b'must never write outside')
            plan.update(archive=str(root / 'unsafe.zip'), archive_sha256=archive.sha(root / 'unsafe.zip'))
            with self.assertRaisesRegex(ValueError, 'relative'):
                archive.extract(plan, root / 'unsafe-out')
            self.assertFalse((root / 'escape').exists())

    def allocation_fixture(self, root, expert_cap=220):
        plan = json.loads((Path(__file__).with_name('allocation-plan.json')).read_text())
        plan['maximum_expert_jobs'] = expert_cap
        sha = allocation.initialize(root, plan, {"approved_by": "operator", "reference": "synthetic registration check; no model enabled"})
        def campaign(name, cap, source, split="discovery-dev", sample=None):
            sample = sample or name
            return {"campaign": name, "config": {"authorization": {"allocation_sha256": sha, "allocation_root_env": "AVB_TEST_ALLOCATION"},
                    "limits": {"campaign_usd_micros": cap}, "provider": {"model": plan["candidate_primary_model"]},
                    "mode": "formal" if split == "sealed-confirmation" else "development"},
                    "trials": [{"sample_sha256": sample, "arm": "native", "repeat": 0,
                                "source_family": source, "split": split, "task_id": "V04"}],
                    "samples": [{"id": sample, "sha256": sample}]}
        return campaign

    def test_global_expert_job_cap_duplicate_and_changed_request(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make = self.allocation_fixture(root / 'allocation', expert_cap=2)
            campaigns = []
            for i in range(3):
                c = make(f'campaign-{i}', 1_000_000, f'source-{i}')
                campaigns.append(c)
                with patch('agent_video_bench.campaign.open_campaign', return_value=(c, None, None)):
                    allocation.enroll(root / 'allocation', 'unused')

            def bundle(name, c, expert='expert-one'):
                path = root / name
                identity = {'model_id': expert}
                spec = {'identity': identity}
                request = {'campaign': c['campaign'], 'worker_spec_sha256': digest(spec),
                           'expert_identity_sha256': digest(identity), 'sample_sha256': c['samples'][0]['sha256']}
                key = digest(request)
                write_json(path / 'worker-spec.json', spec)
                write_json(path / 'requests' / (key + '.json'), request)
                write_json(path / 'bundle.json', {'schema': 'avb.expert-bundle.v1', 'campaign': c['campaign'],
                           'worker_spec_sha256': digest(spec), 'requests': [key]})
                return path, key

            first, key = bundle('first', campaigns[0])
            row = allocation.enroll_expert_bundle(root / 'allocation', first)
            self.assertEqual(allocation.enroll_expert_bundle(root / 'allocation', first), row)
            # Different bundle bytes cannot create another allowance for the
            # same physical same-input expert inference.
            duplicate, _ = bundle('duplicate', campaigns[0])
            value = load_json(duplicate / 'bundle.json'); value['copy_note'] = 'different envelope'
            write_json(duplicate / 'bundle.json', value)
            with self.assertRaisesRegex(Invalid, 'Duplicate'):
                allocation.enroll_expert_bundle(root / 'allocation', duplicate)
            second, _ = bundle('second', campaigns[1])
            allocation.enroll_expert_bundle(root / 'allocation', second)
            third, _ = bundle('third', campaigns[2])
            with self.assertRaises(LimitReached):
                allocation.enroll_expert_bundle(root / 'allocation', third)
            self.assertEqual(allocation.summary(root / 'allocation')['enrolled_expert_jobs'], 2)
            write_json(first / 'requests' / (key + '.json'), {'changed': True})
            with self.assertRaises(Invalid):
                allocation.enroll_expert_bundle(root / 'allocation', first)

    def test_terminal_settlement_releases_only_known_cost_and_closes_execution(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); make = self.allocation_fixture(root / 'allocation')
            locked = make('closed', 1_050_000_000, 'source-closed')
            with patch('agent_video_bench.campaign.open_campaign', return_value=(locked, None, None)):
                allocation.enroll(root / 'allocation', 'unused')
            campaign = root / 'campaign'; campaign.mkdir()
            summary = {'usage': {'usd_micros': 10_000_000}, 'unresolved_requests': 0, 'needs_review': False}
            sealed = {'summary': summary, 'members': [{'state': 'completed'}]}
            write_json(campaign / 'prediction-seal.json', sealed)
            ledger = SimpleNamespace(summary=lambda: summary)
            with patch('agent_video_bench.evaluation.verified_seal', return_value=(locked, sealed)), patch(
                    'agent_video_bench.campaign.open_campaign', return_value=(locked, ledger, {})), patch(
                    'agent_video_bench.accounting.abandonment_summary', return_value={'abandoned_requests': 0}):
                receipt = allocation.settle(root / 'allocation', campaign)
                self.assertEqual(allocation.settle(root / 'allocation', campaign), receipt)
            self.assertEqual(receipt['released_usd_micros'], 1_040_000_000)
            self.assertEqual(allocation.summary(root / 'allocation')['unallocated_usd_micros'], 1_040_000_000)
            with patch.dict(os.environ, {'AVB_TEST_ALLOCATION': str(root / 'allocation')}), self.assertRaisesRegex(Invalid, 'closed'):
                allocation.require_enrolled(locked)
            ledger.summary = lambda: {**summary, 'unresolved_requests': 1}
            with patch('agent_video_bench.evaluation.verified_seal', return_value=(locked, sealed)), patch(
                    'agent_video_bench.campaign.open_campaign', return_value=(locked, ledger, {})), self.assertRaises(NeedsReview):
                allocation.settle(root / 'allocation', campaign)

    def test_unresolved_receipt_holds_every_campaign_and_preserves_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); make = self.allocation_fixture(root)
            first = make('first', 36_000_000, 'first-source')
            second = make('second', 60_000_000, 'second-source')
            for locked in (first, second):
                with patch('agent_video_bench.campaign.open_campaign', return_value=(locked, None, None)):
                    allocation.enroll(root, 'unused')
            with patch.dict(os.environ, {'AVB_TEST_ALLOCATION': str(root)}):
                allocation.require_enrolled(second)
                evidence = {'campaign': 'first', 'request_sha256': 'a' * 64}
                a = allocation.hold(root, 'Original HTTP receipt unavailable', evidence)
                self.assertEqual(allocation.hold(root, 'Original HTTP receipt unavailable', evidence), a)
                for locked in (first, second):
                    with self.assertRaisesRegex(NeedsReview, 'receipt reconciliation'):
                        allocation.require_enrolled(locked)
                spec = {'authorization': first['config']['authorization']}
                with self.assertRaisesRegex(NeedsReview, 'receipt reconciliation'):
                    allocation.require_expert_enrolled('unused', spec)
            status = allocation.summary(root)
            self.assertEqual(status['reserved_campaign_caps_usd_micros'], 96_000_000)
            self.assertEqual(len(status['execution_holds']), 1)

    def test_single_allocation_cap_cannot_be_copied_between_campaigns(self):
        with tempfile.TemporaryDirectory() as temporary:
            make = self.allocation_fixture(temporary)
            first = make("first", 600_000_000, "source-one")
            second = make("second", 450_000_000, "source-two")
            with patch("agent_video_bench.campaign.open_campaign", return_value=(first, None, None)):
                allocation.enroll(temporary, "unused"); allocation.enroll(temporary, "unused")
            with patch("agent_video_bench.campaign.open_campaign", return_value=(second, None, None)):
                allocation.enroll(temporary, "unused")
            self.assertEqual(allocation.summary(temporary)["unallocated_usd_micros"], 0)
            third = make("third", 1, "source-three")
            with patch("agent_video_bench.campaign.open_campaign", return_value=(third, None, None)), self.assertRaises(LimitReached):
                allocation.enroll(temporary, "unused")
            with patch.dict(os.environ, {"AVB_TEST_ALLOCATION": temporary}):
                allocation.require_enrolled(first)
                with self.assertRaises(Invalid):
                    allocation.require_enrolled(third)

    def test_cross_campaign_exposure_and_duplicate_trials_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            make = self.allocation_fixture(temporary)
            first = make("development", 10_000_000, "same-original-video")
            with patch("agent_video_bench.campaign.open_campaign", return_value=(first, None, None)):
                allocation.enroll(temporary, "unused")
            for other in [make("formal", 10_000_000, "same-original-video", "sealed-confirmation"),
                          make("duplicate", 10_000_000, "same-original-video", sample="development")]:
                with patch("agent_video_bench.campaign.open_campaign", return_value=(other, None, None)), self.assertRaises(Invalid):
                    allocation.enroll(temporary, "unused")

    def test_complete_download_reentry_and_tamper(self):
        data = b"complete official bytes"
        asset = {"name": "data.zip", "url": "https://example.org/asset", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        plan = {"schema": "avb.public-assets.v1", "assets": [asset], "deadline_epoch": time.time() + 300,
                "maximum_bytes": 1000, "reserve_free_bytes": 1, "maximum_attempts_per_asset": 2}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(assets.urllib.request, "urlopen", return_value=Response(data)) as call:
                self.assertEqual(assets.run(plan, root)["completed"], 1)
                self.assertEqual(assets.run(plan, root)["completed"], 1)
                self.assertEqual(call.call_count, 1)
            (root / "data.zip").chmod(0o600); (root / "data.zip").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                assets.run(plan, root)

    def test_resumed_range_must_match(self):
        data = b"abcdef"
        asset = {"name": "data.zip", "url": "https://example.org/asset", "bytes": 6, "sha256": hashlib.sha256(data).hexdigest()}
        plan = {"schema": "avb.public-assets.v1", "assets": [asset], "deadline_epoch": time.time() + 300,
                "maximum_bytes": 1000, "reserve_free_bytes": 1, "maximum_attempts_per_asset": 2}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / "data.zip.partial").write_bytes(b"abc")
            with patch.object(assets.urllib.request, "urlopen", return_value=Response(b"def", 200)):
                self.assertEqual(assets.run(plan, root)["completed"], 0)
            self.assertEqual((root / "data.zip.partial").read_bytes(), b"abc")
            with patch.object(assets.urllib.request, "urlopen", return_value=Response(b"def", 206, {"Content-Range": "bytes 3-5/6"})):
                self.assertEqual(assets.run(plan, root)["completed"], 1)
            self.assertEqual((root / "data.zip").read_bytes(), data)

    def test_public_first_download_is_sealed_but_unverified_partials_never_resume(self):
        data = b"public author-linked checkpoint"
        asset = {"name": "model.pth", "url": "https://drive.usercontent.google.com/download?id=public_file_123&export=download&confirm=t",
                 "bytes": len(data), "first_download_evidence_sha256": "a" * 64}
        plan = {"schema": "avb.public-assets.v1", "assets": [asset], "deadline_epoch": time.time() + 300,
                "maximum_bytes": 1000, "reserve_free_bytes": 1, "maximum_attempts_per_asset": 1}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(assets.urllib.request, "urlopen", return_value=Response(data)) as call:
                first = assets.run(plan, root)
                self.assertEqual(first["completed"], 1)
                self.assertIn("no upstream checksum", first["assets"]["model.pth"]["content_identity"])
                self.assertEqual(assets.run(plan, root)["completed"], 1)
                self.assertEqual(call.call_count, 1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / "model.pth.partial").write_bytes(data[:5])
            with patch.object(assets.urllib.request, "urlopen") as call:
                self.assertEqual(assets.run(plan, root)["assets"]["model.pth"]["state"], "unverifiable_partial_no_resume")
                call.assert_not_called()
        with self.assertRaises(ValueError):
            assets.validate({**plan, "maximum_attempts_per_asset": 2})
        with self.assertRaises(ValueError):
            assets.validate({**plan, "assets": [{**asset, "url": asset["url"] + "&token=not_allowed"}]})

    def test_download_scope_deadline_and_capacity(self):
        asset = {"name": "a.zip", "url": "https://example.org/a", "bytes": 10, "etag": '"frozen"'}
        plan = {"schema": "avb.public-assets.v1", "assets": [asset], "deadline_epoch": time.time() - 1,
                "maximum_bytes": 10, "reserve_free_bytes": 1, "maximum_attempts_per_asset": 2}
        with tempfile.TemporaryDirectory() as temporary, patch.object(assets.urllib.request, "urlopen") as call:
            self.assertEqual(assets.run(plan, temporary)["completed"], 0)
            call.assert_not_called()
        with self.assertRaises(ValueError):
            assets.validate({**plan, "maximum_bytes": 9})
        with self.assertRaises(ValueError):
            assets.validate({**plan, "assets": [{**asset, "name": "../escape"}]})

    def test_numeric_pickle_and_forbidden_global(self):
        expected = {"video": np.zeros((3, 2, 2, 3), dtype=np.uint8), "points": np.ones((2, 3, 2), dtype=np.float32) / 4,
                    "occluded": np.zeros((2, 3), dtype=bool)}
        for protocol in (2, 4, 5):
            actual = tap.NumericUnpickler(io.BytesIO(pickle.dumps(expected, protocol=protocol))).load()
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])
        # A malicious GLOBAL must be rejected before REDUCE can execute it.
        with self.assertRaises(ValueError):
            tap.NumericUnpickler(io.BytesIO(b"cos\nsystem\n(S'false'\ntR.")).load()

    def test_full_component_export_and_resume(self):
        example = {"video": np.zeros((3, 2, 2, 3), dtype=np.uint8), "points": np.ones((2, 3, 2), dtype=np.float32) / 4,
                   "occluded": np.array([[True, False, False], [False, True, False]])}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); archive = root / "davis.zip"
            with zipfile.ZipFile(archive, "w") as target:
                target.writestr("official/tapvid_davis.pkl", pickle.dumps({f"source-{i}": example for i in range(30)}, protocol=4))
            sha = tap.file_hash(archive); out = root / "safe"
            first = tap.export(archive, sha, "davis", out)
            self.assertEqual((len(first["videos"]), first["full_frames"], first["first_queries"]), (30, 90, 60))
            self.assertEqual(tap.export(archive, sha, "davis", out), first)
            self.assertEqual(len(first["files"]), 90)
            with self.assertRaises(ValueError):
                tap.export(archive, "0" * 64, "davis", out)

    def test_private_authentication_handle_without_reading(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "deployment-key"; path.write_text("synthetic-test-credential")
            provider = {"key_file_env": "AVB_TEST_CREDENTIAL_HANDLE"}
            with patch.dict(os.environ, {"AVB_TEST_CREDENTIAL_HANDLE": str(path)}):
                path.chmod(0o644)
                with self.assertRaises(Invalid):
                    authentication_handle(provider)
                path.chmod(0o600)
                with patch.object(Path, "read_bytes", side_effect=AssertionError("must not read credential")), patch.object(Path, "read_text", side_effect=AssertionError("must not read credential")):
                    self.assertEqual(authentication_handle(provider), ("file", str(path)))

    def test_trusted_expert_can_only_write_output_and_cannot_read_gt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, adapter, output = (root / n for n in ("input", "adapter", "output"))
            for p in (inputs, adapter, output):
                p.mkdir()
            (root / "private-gt.txt").write_text("hidden evaluator fixture")
            (inputs / "rgb.txt").write_text("public pixels")
            program = adapter / "expert.py"
            program.write_text("import pathlib,sys,socket\n"
                "source,out,hidden=map(pathlib.Path,sys.argv[1:])\n"
                "assert source.read_text()=='public pixels'\n"
                "assert not hidden.exists()\n"
                "try:\n source.write_text('corrupt')\nexcept OSError:pass\nelse:raise RuntimeError('input writable')\n"
                "(out/'prediction.json').write_text('{}')\n")
            result = offline_command([sys.executable, str(program), str(inputs / "rgb.txt"), str(output), str(root / "private-gt.txt")],
                cwd=adapter, log=root / "log", timeout=10, devices="minimal",
                read_only=[Path(sys.prefix), adapter, inputs], writable=[output])
            self.assertEqual(result["returncode"], 0, (root / "log").read_text())
            self.assertEqual((output / "prediction.json").read_text(), "{}")
            self.assertEqual((inputs / "rgb.txt").read_text(), "public pixels")


if __name__ == "__main__":
    unittest.main()
