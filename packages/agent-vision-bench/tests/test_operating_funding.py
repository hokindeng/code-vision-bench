"""Operating funding preserves the original experiment and uncertain bills."""
import copy
from pathlib import Path
import tempfile
import unittest

from agent_video_bench import allocation
from agent_video_bench.common import Invalid, NeedsReview, digest, file_hash, load_json, write_json


class OperatingFundingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        repo = Path(__file__).resolve().parents[3]
        plan = load_json(Path(__file__).with_name('allocation-plan.json'))
        allocation.initialize(self.root, plan, {'approved_by': 'operator', 'reference': 'Engineering only'})
        self.document = load_json(self.root / 'allocation.json')
        self.amendment = {
            'schema': 'avb.operating-funding.v1', 'allocation_sha256': digest(self.document),
            'approved_by': 'operator', 'authorization_reference': 'Explicit synthetic operating delegation',
            'original_api_cap_usd_micros': 1_050_000_000, 'api_cap_usd_micros': 3_348_000_000,
            'maximum_agent_sessions': 279, 'episode_scientific_cap_usd_micros': 12_000_000,
            'rationale': 'Cover the existing finite scope without changing any episode'}

    def test_append_is_idempotent_and_never_releases_a_request_hold(self):
        allocation.hold(self.root, 'Original reply unresolved', {'original_attempt': 'fixture'})
        before = load_json(self.root / 'registry.json')
        identity = file_hash(self.root / 'allocation.json')
        first = allocation.amend_funding(self.root, self.amendment)
        self.assertEqual(allocation.amend_funding(self.root, self.amendment), first)
        self.assertEqual(file_hash(self.root / 'allocation.json'), identity)
        after = load_json(self.root / 'registry.json')
        self.assertEqual({k: v for k, v in after.items() if k != 'funding_amendment_sha256'}, before)
        self.assertEqual(allocation.effective_api_cap(self.root), 3_348_000_000)
        self.assertEqual(allocation.summary(self.root)['original_api_cap_usd_micros'], 1_050_000_000)
        with self.assertRaises(NeedsReview):
            allocation.check_execution_holds(self.root)

    def test_wrong_scope_unbound_identity_and_overwriting_funding_are_rejected(self):
        for change in [{'maximum_agent_sessions': 280}, {'allocation_sha256': '0' * 64},
                       {'api_cap_usd_micros': 3_348_000_001}, {'approved_by': ''},
                       {'original_api_cap_usd_micros': 1}, {'new_model': 'unreviewed'}]:
            with self.subTest(change=change), self.assertRaises(Invalid):
                allocation.amend_funding(self.root, {**self.amendment, **change})
        allocation.amend_funding(self.root, self.amendment)
        with self.assertRaises(Invalid):
            allocation.amend_funding(self.root, {**self.amendment, 'api_cap_usd_micros': 2_000_000_000})
        changed = copy.deepcopy(self.amendment)
        changed['api_cap_usd_micros'] -= 1
        write_json(self.root / 'funding-amendment.json', changed)
        with self.assertRaises(Invalid):
            allocation.effective_api_cap(self.root)


if __name__ == '__main__':
    unittest.main()
