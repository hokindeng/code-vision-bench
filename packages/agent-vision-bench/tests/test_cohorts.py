"""Exposure labels cannot turn a historical audit into fresh confirmation."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_video_bench import allocation
from agent_video_bench.campaign import formal_acceptance
from agent_video_bench.common import Invalid, digest, load_json, write_json
from agent_video_bench.fixtures import make_samples
from agent_video_bench.manifest import Sample
import test_allocation_readiness as readiness_tests


class CohortTests(unittest.TestCase):
    def test_audit_requires_exact_frozen_membership_and_exposure_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            helper = readiness_tests.AllocationReadinessTests()
            document, ready = helper.fixture(root / 'allocation')
            locked = helper.formal_campaign(root / 'campaign', document, ready)
            locked['trials'][0]['split'] = 'official-audit'
            path = root / 'campaign/formal-acceptance.json'
            receipt = load_json(path)
            with self.assertRaisesRegex(Invalid, 'exact selection and exposure'):
                formal_acceptance(locked, path)
            receipt['cohort_audit'] = {
                'schema': 'avb.cohort-audit.v1', 'sample_cohorts': {'sample': 'official-audit'},
                'selection_receipt_sha256': digest('synthetic selection receipt'),
                'exposure_receipt_sha256': digest('synthetic exposure receipt'),
                'confirmation_excludes_exposed_families': True,
            }
            def check(value):
                write_json(path, value)
                locked['config']['formal_acceptance_sha256'] = digest(value)
                return formal_acceptance(locked, path)
            self.assertEqual(check(receipt), receipt)
            for change in ({'sample_cohorts': {'sample': 'sealed-confirmation'}},
                           {'sample_cohorts': {}}, {'confirmation_excludes_exposed_families': False},
                           {'exposure_receipt_sha256': ''}):
                bad = copy.deepcopy(receipt); bad['cohort_audit'].update(change)
                with self.subTest(change=change), self.assertRaises(Invalid):
                    check(bad)

    def test_an_audit_source_cannot_later_enter_confirmation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); helper = readiness_tests.AllocationReadinessTests()
            document, ready = helper.fixture(root / 'allocation')
            first = helper.formal_campaign(root / 'first', document, ready)
            first['trials'][0]['split'] = 'official-audit'
            receipt = load_json(root / 'first/formal-acceptance.json')
            receipt['cohort_audit'] = {'schema': 'avb.cohort-audit.v1',
                'sample_cohorts': {'sample': 'official-audit'},
                'selection_receipt_sha256': digest('fixture'), 'exposure_receipt_sha256': digest('fixture'),
                'confirmation_excludes_exposed_families': True}
            write_json(root / 'first/formal-acceptance.json', receipt)
            first['config']['formal_acceptance_sha256'] = digest(receipt)
            with patch('agent_video_bench.campaign.open_campaign', return_value=(first, None, None)):
                allocation.enroll(root / 'allocation', root / 'first')
            second = helper.formal_campaign(root / 'second', document, ready)
            second['campaign'] = 'another-fixture'
            second['trials'][0]['repeat'] = 1
            with patch('agent_video_bench.campaign.open_campaign', return_value=(second, None, None)):
                with self.assertRaisesRegex(Invalid, 'Source family straddles'):
                    allocation.enroll(root / 'allocation', root / 'second')

    def test_exposure_metadata_stays_outside_agent_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = Path(make_samples(root / 'data', ['V08'])[0])
            sample = load_json(path); sample['split'] = 'official-audit'
            sample['provenance']['exposure'] = 'PRIVATE-EXPOSURE-RECEIPT'
            write_json(path, sample)
            view = Sample(path).public_view()
            self.assertNotIn('split', view)
            self.assertNotIn('provenance', view)
            self.assertNotIn('PRIVATE-EXPOSURE-RECEIPT', str(view))
