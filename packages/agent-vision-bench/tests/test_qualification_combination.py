"""Retained failures and repeats cannot inflate cross-runtime qualification."""
import copy
from pathlib import Path
import tempfile
import unittest

from agent_video_bench.common import Invalid, digest, file_hash, write_json
from agent_video_bench.readiness import combine_qualifications


class QualificationCombinationTests(unittest.TestCase):
    def fixture(self, root):
        requirements = {task: {'minimum_complete_frames': 100, 'minimum_paired_inputs': 1}
                        for task in ['V01', 'V02']}
        evidence, envelopes = [], []
        for index, task in enumerate(['V01', 'V02']):
            observation = {'campaign': digest(['campaign', index]), 'sample_sha256': digest(['sample', index]),
                'source_family': 'source-' + str(index), 'frames': 100, 'synthetic': False,
                'all_paired_outputs_complete': True, 'real_model_and_expert_evidence': True,
                'native_cost_usd_micros': 100, 'one_pass_cost_usd_micros': 100, 'quality_used_for_selection': False}
            report = {'schema': 'avb.qualification-report.v1', 'expected_model': 'engineering-model',
                'plan_sha256': digest(['qualification-plan', index]), 'model_requests': 0, 'gpu_operations': 0,
                'formal_execution_enabled': False, 'allocation_holds_released': 0, 'blockers': [],
                'pipelines': [{'pipeline_sha256': digest(['pipeline', index]), 'verified_stages': 8, 'planned_stages': 8}],
                'protocols': {task: {'requirements': requirements[task], 'observations': [observation]}}}
            envelope = {'original_source_revision': digest(['runtime', index]), 'qualification': report}
            path = root / (str(index) + '.json'); write_json(path, envelope)
            evidence.append({'path': str(path), 'sha256': file_hash(path),
                'source_revision': envelope['original_source_revision'], 'plan_sha256': report['plan_sha256']})
            envelopes.append(envelope)
        return {'schema': 'avb.qualification-combination-plan.v1', 'expected_model': 'engineering-model',
                'protocols': requirements, 'evidence': evidence}, envelopes

    def test_complete_original_receipts_combine_without_enabling_formal_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); plan, _ = self.fixture(root)
            result = combine_qualifications(plan, root / 'combined.json')
            self.assertTrue(result['real_development_qualified'])
            self.assertEqual({t: r['real_paired_inputs'] for t, r in result['protocols'].items()}, {'V01': 1, 'V02': 1})
            self.assertFalse(result['formal_execution_enabled'])
            self.assertEqual(result['model_requests'], 0)
            self.assertEqual(result['allocation_holds_released'], 0)

    def test_false_claim_synthetic_missing_or_short_pairs_never_qualify(self):
        for change in [{'synthetic': True}, {'all_paired_outputs_complete': False},
                       {'real_model_and_expert_evidence': False}, {'frames': 99}, {'native_cost_usd_micros': 0}]:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); plan, envelopes = self.fixture(root)
                report = envelopes[0]['qualification']; report['real_development_qualified'] = True
                report['protocols']['V01']['observations'][0].update(change)
                path = Path(plan['evidence'][0]['path']); write_json(path, envelopes[0])
                plan['evidence'][0]['sha256'] = file_hash(path)
                result = combine_qualifications(plan, root / 'combined.json')
                self.assertFalse(result['real_development_qualified'])

    def test_duplicate_runtime_plan_threshold_or_changed_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); plan, envelopes = self.fixture(root)
            for label in ['duplicate', 'source', 'plan', 'threshold', 'hash']:
                modified = copy.deepcopy(plan)
                if label == 'duplicate': modified['evidence'].append(modified['evidence'][0])
                elif label == 'source': modified['evidence'][0]['source_revision'] = digest('other')
                elif label == 'plan': modified['evidence'][0]['plan_sha256'] = digest('other')
                elif label == 'threshold': modified['protocols']['V01']['minimum_complete_frames'] = 1
                else: modified['evidence'][0]['sha256'] = digest('other')
                with self.subTest(label=label), self.assertRaises(Invalid):
                    combine_qualifications(modified, root / (label + '.json'))

    def test_repeat_does_not_add_video_and_incomplete_pipeline_blocks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); plan, envelopes = self.fixture(root)
            report = envelopes[0]['qualification']
            repeat = copy.deepcopy(report['protocols']['V01']['observations'][0])
            repeat['campaign'] = digest('repeat-campaign')
            report['protocols']['V01']['observations'].append(repeat)
            report['pipelines'][0]['verified_stages'] = 7
            path = Path(plan['evidence'][0]['path']); write_json(path, envelopes[0]); plan['evidence'][0]['sha256'] = file_hash(path)
            result = combine_qualifications(plan, root / 'combined.json')
            self.assertEqual(result['protocols']['V01']['evidence_inputs'], 2)
            self.assertEqual(result['protocols']['V01']['real_paired_inputs'], 1)
            self.assertFalse(result['real_development_qualified'])
            self.assertTrue(result['blockers'])


if __name__ == '__main__':
    unittest.main()
