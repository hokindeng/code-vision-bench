"""A reduced input population cannot expand total work or erase prior evidence."""
import copy
from pathlib import Path
import tempfile
import unittest

from agent_video_bench import allocation
from agent_video_bench.common import Invalid, LimitReached, NeedsReview, digest, file_hash, load_json, write_json
from agent_video_bench.fixtures import make_samples
from agent_video_bench.operating_scope import (amend_followup_scope, amend_scope, effective_scope_plan,
    input_length_decision, validate_input_length_policy, validate_new_input_lengths)


class OperatingScopeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        repo = Path(__file__).resolve().parents[3]
        plan = load_json(Path(__file__).with_name('allocation-plan.json'))
        allocation.initialize(self.root, plan, {'approved_by': 'operator', 'reference': 'Synthetic engineering test'})
        self.document = load_json(self.root / 'allocation.json')
        targets = {**plan['formal_input_targets'], 'V02': 33, 'V07': 8}
        self.amendment = {'schema': 'avb.operating-scope.v1',
            'allocation_sha256': digest(self.document), 'approved_by': 'operator',
            'authorization_reference': 'Synthetic approved length reduction',
            'original_manifest_sha256': '1' * 64, 'revised_manifest_sha256': '2' * 64,
            'maximum_input_frames': 5000, 'formal_input_targets': targets,
            'formal_inputs': 172, 'formal_agent_sessions': 220,
            'shared_development_agent_sessions': 59, 'maximum_agent_sessions': 279,
            'rationale': 'Redistribute five deferred formal sessions inside the original total'}

    @staticmethod
    def entry(count, mode='development', task='V02'):
        return {'mode': mode, 'trials': [{'sample_sha256': mode + str(i), 'source_family': mode + str(i),
                'arm': 'native', 'repeat': 0, 'task_id': task, 'split': 'sealed-confirmation' if mode == 'formal' else 'discovery-dev'}
                for i in range(count)]}

    def test_append_is_idempotent_preserves_original_document_and_holds(self):
        allocation.hold(self.root, 'Original unresolved response', {'request': 'synthetic'})
        before = load_json(self.root / 'registry.json')
        original = file_hash(self.root / 'allocation.json')
        result = amend_scope(self.root, self.amendment)
        self.assertEqual(amend_scope(self.root, self.amendment), result)
        self.assertEqual(file_hash(self.root / 'allocation.json'), original)
        after = load_json(self.root / 'registry.json')
        self.assertEqual({k:v for k,v in after.items() if k != 'scope_amendment_sha256'}, before)
        summary = allocation.summary(self.root)
        self.assertEqual(summary['effective_formal_inputs'], 172)
        self.assertEqual(summary['effective_development_agent_sessions'], 59)
        with self.assertRaises(NeedsReview):
            allocation.check_execution_holds(self.root)

    def test_phase_transfer_does_not_expand_total_or_task_denominators(self):
        with self.assertRaises(LimitReached):
            allocation._validate_scope(self.document['plan'], [self.entry(55)])
        amend_scope(self.root, self.amendment)
        plan = effective_scope_plan(self.root)
        allocation._validate_scope(plan, [self.entry(59)])
        with self.assertRaises(LimitReached):
            allocation._validate_scope(plan, [self.entry(60)])
        with self.assertRaises(LimitReached):
            allocation._validate_scope(plan, [self.entry(34, 'formal')])
        with self.assertRaises(Invalid):
            allocation._validate_scope(plan, [self.entry(1), self.entry(1)])

    def test_unbound_expanded_or_tampered_scope_is_rejected(self):
        changes = [{'maximum_agent_sessions': 280}, {'shared_development_agent_sessions': 60},
                   {'allocation_sha256': '0' * 64}, {'formal_inputs': 175},
                   {'formal_input_targets': {**self.amendment['formal_input_targets'], 'V02': 36}},
                   {'revised_manifest_sha256': 'unbound'}, {'maximum_input_frames': 0},
                   {'approved_by': ''}, {'new_model': 'changed'}]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(Invalid):
                amend_scope(self.root, {**self.amendment, **change})
        amend_scope(self.root, self.amendment)
        with self.assertRaises(Invalid):
            amend_scope(self.root, {**self.amendment, 'maximum_input_frames': 6000})
        changed = copy.deepcopy(self.amendment)
        changed['maximum_input_frames'] = 6000
        write_json(self.root / 'scope-amendment.json', changed)
        with self.assertRaises(Invalid):
            effective_scope_plan(self.root)

    def test_existing_formal_members_cannot_be_removed_after_enrollment(self):
        state = load_json(self.root / 'registry.json')
        state['campaigns']['already-enrolled'] = self.entry(35, 'formal')
        write_json(self.root / 'registry.json', state)
        with self.assertRaises(LimitReached):
            amend_scope(self.root, self.amendment)
        self.assertFalse((self.root / 'scope-amendment.json').exists())
        self.assertEqual(load_json(self.root / 'registry.json'), state)

    def test_new_input_length_is_checked_against_unchanged_manifest(self):
        path = Path(make_samples(self.root / 'inputs', ['V02'])[0])
        manifest = load_json(path)
        locked = {'samples': [{'path': str(path), 'sha256': digest(manifest)}]}
        validate_new_input_lengths(locked, {'maximum_input_frames': 3})
        with self.assertRaisesRegex(Invalid, 'frame limit'):
            validate_new_input_lengths(locked, {'maximum_input_frames': 2})
        manifest['frames'].pop()
        write_json(path, manifest)
        with self.assertRaisesRegex(Invalid, 'changed'):
            validate_new_input_lengths(locked, {'maximum_input_frames': 3})

    def followup(self):
        return {'schema': 'avb.operating-scope-followup.v1',
            'allocation_sha256': digest(self.document), 'approved_by': 'operator',
            'authorization_reference': 'Synthetic explicit further length reduction',
            'previous_scope_sha256': digest(self.amendment),
            'previous_manifest_sha256': self.amendment['revised_manifest_sha256'],
            'revised_manifest_sha256': '3' * 64, 'maximum_input_frames': 5000,
            'protocol_maximum_input_frames': {task: 3000 if task in ['V02', 'V03'] else 5000
                for task in self.amendment['formal_input_targets']},
            'formal_input_targets': {**self.amendment['formal_input_targets'], 'V02': 27},
            'formal_inputs': 166, 'formal_agent_sessions': 211,
            'shared_development_agent_sessions': 59, 'maximum_agent_sessions': 279,
            'rationale': 'Leave the additional nine deferred places unassigned'}

    def test_followup_preserves_initial_scope_holds_and_spare_capacity(self):
        amend_scope(self.root, self.amendment)
        allocation.hold(self.root, 'Existing unresolved request', {'id': 'original'})
        before = load_json(self.root / 'registry.json')
        original_bytes = (self.root / 'scope-amendment.json').read_bytes()
        amendment = self.followup()
        result = amend_followup_scope(self.root, amendment)
        self.assertEqual(result, amend_followup_scope(self.root, amendment))
        self.assertEqual(result['unassigned_session_capacity'], 9)
        self.assertEqual((self.root / 'scope-amendment.json').read_bytes(), original_bytes)
        state = load_json(self.root / 'registry.json')
        self.assertEqual({k: v for k, v in state.items() if k != 'scope_followups'}, before)
        summary = allocation.summary(self.root)
        self.assertEqual(summary['effective_formal_inputs'], 166)
        self.assertEqual(summary['effective_formal_agent_sessions'], 211)
        self.assertEqual(summary['effective_development_agent_sessions'], 59)
        self.assertEqual(summary['scope_followup_sha256'], digest(amendment))
        with self.assertRaises(NeedsReview):
            allocation.check_execution_holds(self.root)

    def test_followup_rejects_expansion_or_wrong_predecessor(self):
        amend_scope(self.root, self.amendment)
        amendment = self.followup()
        changes = [{'previous_scope_sha256': '4' * 64}, {'previous_manifest_sha256': '4' * 64},
            {'formal_agent_sessions': 221}, {'shared_development_agent_sessions': 60},
            {'maximum_agent_sessions': 280}, {'maximum_input_frames': 5001},
            {'protocol_maximum_input_frames': {'V02': 3000}},
            {'protocol_maximum_input_frames': {**amendment['protocol_maximum_input_frames'], 'V03': 6000}},
            {'formal_input_targets': {**amendment['formal_input_targets'], 'V07': 9}},
            {'revised_manifest_sha256': 'unbound'}, {'approved_by': ''}]
        before = load_json(self.root / 'registry.json')
        for change in changes:
            with self.subTest(change=change), self.assertRaises(Invalid):
                amend_followup_scope(self.root, {**amendment, **change})
        self.assertEqual(load_json(self.root / 'registry.json'), before)

    def test_followup_blocks_even_small_existing_formal_enrollment(self):
        amend_scope(self.root, self.amendment)
        state = load_json(self.root / 'registry.json')
        state['campaigns']['formal-started'] = self.entry(1, 'formal')
        write_json(self.root / 'registry.json', state)
        with self.assertRaisesRegex(Invalid, 'formal enrollment'):
            amend_followup_scope(self.root, self.followup())
        self.assertEqual(load_json(self.root / 'registry.json'), state)

    def test_followup_protocol_bounds_keep_complete_offline_inputs(self):
        amend_scope(self.root, self.amendment)
        amendment = self.followup()
        amendment['protocol_maximum_input_frames']['V02'] = 2
        amend_followup_scope(self.root, amendment)
        plan = effective_scope_plan(self.root)
        samples = make_samples(self.root / 'inputs', ['V02', 'V09'])
        for name in samples:
            manifest = load_json(name)
            locked = {'samples': [{'path': name, 'sha256': digest(manifest)}]}
            if manifest['task_id'] == 'V02':
                with self.assertRaisesRegex(Invalid, 'frame limit'):
                    validate_new_input_lengths(locked, plan)
            else:
                validate_new_input_lengths(locked, plan)

    def test_followup_chain_tampering_is_not_ignored(self):
        amend_scope(self.root, self.amendment)
        amendment = self.followup()
        amend_followup_scope(self.root, amendment)
        state = load_json(self.root / 'registry.json')
        path = self.root / state['scope_followups'][0]['file']
        changed = {**amendment, 'formal_agent_sessions': 212}
        write_json(path, changed)
        with self.assertRaisesRegex(Invalid, 'changed'):
            effective_scope_plan(self.root)
        write_json(path, amendment)
        state['scope_followups'][0]['file'] = '../elsewhere.json'
        write_json(self.root / 'registry.json', state)
        with self.assertRaisesRegex(Invalid, 'path'):
            effective_scope_plan(self.root)

    def test_followup_receipt_before_registry_can_be_recovered_without_rewriting(self):
        amend_scope(self.root, self.amendment)
        amendment = self.followup()
        path = self.root / 'scope-amendments' / (digest(amendment) + '.json')
        write_json(path, amendment, immutable=True)
        before = path.read_bytes()
        amend_followup_scope(self.root, amendment)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(effective_scope_plan(self.root)['formal_inputs'], 166)

    def duration_followup(self):
        earlier = self.followup()
        return {**earlier, 'schema': 'avb.operating-scope-followup.v2',
            'previous_scope_sha256': digest(earlier), 'previous_manifest_sha256': '3' * 64,
            'revised_manifest_sha256': '4' * 64,
            'protocol_maximum_input_frames': {**earlier['protocol_maximum_input_frames'], 'V02': 1800},
            'protocol_duration_limits': {task: {'maximum_seconds': seconds,
                'measurement': 'public_input_duration' if task == 'V09' else 'timestamp_span_plus_median_step'}
                for task, seconds in {'V03': 60, 'V06': 30, 'V07': 60, 'V08': 30, 'V09': 150}.items()},
            'formal_input_targets': {'V01': 11, 'V02': 13, 'V03': 6, 'V04': 28,
                'V05': 6, 'V06': 7, 'V07': 3, 'V08': 18, 'V09': 35},
            'formal_inputs': 127, 'formal_agent_sessions': 163}

    def test_duration_scope_appends_without_releasing_hold_or_rewriting_history(self):
        amend_scope(self.root, self.amendment)
        amend_followup_scope(self.root, self.followup())
        allocation.hold(self.root, 'Owner pause; configuration only', {'synthetic': True})
        state = load_json(self.root / 'registry.json')
        history = {p: p.read_bytes() for p in self.root.rglob('scope*.json')}
        amendment = self.duration_followup()
        result = amend_followup_scope(self.root, amendment)
        self.assertEqual(result, amend_followup_scope(self.root, amendment))
        self.assertEqual(result['unassigned_session_capacity'], 57)
        self.assertEqual(effective_scope_plan(self.root)['protocol_duration_limits'], amendment['protocol_duration_limits'])
        after = load_json(self.root / 'registry.json')
        self.assertEqual(after['scope_followups'][:-1], state['scope_followups'])
        self.assertEqual({k:v for k,v in after.items() if k != 'scope_followups'},
                         {k:v for k,v in state.items() if k != 'scope_followups'})
        self.assertTrue(all(p.read_bytes() == raw for p, raw in history.items()))
        with self.assertRaises(NeedsReview):
            allocation.check_execution_holds(self.root)

    def test_duration_bounds_cannot_disappear_or_be_reinterpreted(self):
        amend_scope(self.root, self.amendment)
        amend_followup_scope(self.root, self.followup())
        amendment = self.duration_followup()
        amend_followup_scope(self.root, amendment)
        next_revision = {**amendment, 'previous_scope_sha256': digest(amendment),
                         'previous_manifest_sha256': '4' * 64, 'revised_manifest_sha256': '5' * 64}
        bad = []
        missing = copy.deepcopy(next_revision); missing['protocol_duration_limits'].pop('V08'); bad.append(missing)
        relaxed = copy.deepcopy(next_revision); relaxed['protocol_duration_limits']['V08']['maximum_seconds'] = 31; bad.append(relaxed)
        old = copy.deepcopy(next_revision); old['schema'] = 'avb.operating-scope-followup.v1'; old.pop('protocol_duration_limits'); bad.append(old)
        for candidate in bad:
            with self.subTest(candidate=candidate), self.assertRaises(Invalid):
                amend_followup_scope(self.root, candidate)
        self.assertEqual(effective_scope_plan(self.root)['formal_inputs'], 127)

    def test_duration_includes_last_frame_and_rejects_invalid_timebases(self):
        manifest = load_json(make_samples(self.root / 'timed', ['V08'])[0])
        for frame, t in zip(manifest['frames'], [10, 20, 30]):
            frame['timestamp_s'] = t
        rule = {'maximum_seconds': 30, 'measurement': 'timestamp_span_plus_median_step'}
        policy = {'maximum_input_frames': 5000, 'protocol_maximum_input_frames': {'V08': 5000},
                  'protocol_duration_limits': {'V08': rule}}
        validate_input_length_policy(policy, {'V08'})
        decision = input_length_decision(manifest, policy)
        self.assertTrue(decision['eligible'])
        self.assertEqual(decision['duration_s'], 30)
        manifest['frames'][-1]['timestamp_s'] += 0.002
        self.assertFalse(input_length_decision(manifest, policy)['eligible'])
        for times in ([0, 2, 1], [0, 1, float('nan')], [0, 0, 1]):
            for frame, t in zip(manifest['frames'], times): frame['timestamp_s'] = t
            with self.assertRaises(Invalid): input_length_decision(manifest, policy)
        for maximum in (0, -1, float('inf'), True):
            candidate = copy.deepcopy(policy); candidate['protocol_duration_limits']['V08']['maximum_seconds'] = maximum
            with self.assertRaises(Invalid): validate_input_length_policy(candidate, {'V08'})

    def test_index_clocks_remain_frame_based_and_cannot_be_added_as_seconds(self):
        manifest = load_json(make_samples(self.root / 'index', ['V04'])[0])
        for frame, t in zip(manifest['frames'], [0, 100, 200]): frame['timestamp_s'] = t
        policy = {key: self.duration_followup()[key] for key in
                  ('maximum_input_frames', 'protocol_maximum_input_frames', 'protocol_duration_limits')}
        decision = input_length_decision(manifest, policy)
        self.assertTrue(decision['eligible'])
        self.assertIsNone(decision['duration_s'])
        for task in ['V01', 'V02', 'V04', 'V05']:
            candidate = copy.deepcopy(policy)
            candidate['protocol_duration_limits'][task] = {'maximum_seconds': 30, 'measurement': 'timestamp_span_plus_median_step'}
            with self.assertRaisesRegex(Invalid, 'index clock'):
                validate_input_length_policy(candidate, policy['protocol_maximum_input_frames'])

    def test_campaign_admission_uses_full_qv_duration_and_manifest_identity(self):
        path = Path(make_samples(self.root / 'qv', ['V09'])[0])
        manifest = load_json(path)
        manifest['inputs']['duration_s'] = 150
        write_json(path, manifest)
        policy = {key: self.duration_followup()[key] for key in
                  ('maximum_input_frames', 'protocol_maximum_input_frames', 'protocol_duration_limits')}
        locked = {'samples': [{'path': str(path), 'sha256': digest(manifest)}]}
        validate_new_input_lengths(locked, policy)
        manifest['inputs']['duration_s'] = 150.01
        write_json(path, manifest)
        with self.assertRaisesRegex(Invalid, 'changed'): validate_new_input_lengths(locked, policy)
        locked['samples'][0]['sha256'] = digest(manifest)
        with self.assertRaisesRegex(Invalid, 'duration limit'): validate_new_input_lengths(locked, policy)


if __name__ == '__main__':
    unittest.main()
