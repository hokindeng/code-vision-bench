"""Official-client integration with deterministic responses; no paid API calls."""
import asyncio
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from agent_video_bench import allocation
from agent_video_bench.campaign import open_campaign, prepare, seal
from agent_video_bench.codex_adapter import normalize_payload
from agent_video_bench.codex_client import response_events
from agent_video_bench.codex_runtime import client_command, prepare_client, run_client
from agent_video_bench.common import Invalid, LimitReached, digest, file_hash, load_json
from agent_video_bench.config import CODEX_HARNESS, HARNESS, freeze_identity
from agent_video_bench.fixtures import demo_config, make_samples
from agent_video_bench.runner import run_async


def original_payload():
    return {'model': 'gpt-6.3-astra', 'stream': True, 'store': False,
        'reasoning': {'effort': 'high', 'context': 'all_turns'},
        'instructions': 'Original product instructions',
        'client_metadata': {'not_forwarded': 'installation-id'}, 'prompt_cache_key': 'local-id',
        'input': [{'type': 'additional_tools', 'role': 'developer', 'tools': [
            {'type': 'custom', 'name': 'exec', 'description': 'shared tools'}]},
            {'type': 'message', 'role': 'user', 'content': [
                {'type': 'input_image', 'image_url': 'data:image/png;base64,AAAA'},
                {'type': 'input_text', 'text': 'Original task'}]},
            {'id': 'r1', 'type': 'reasoning', 'encrypted_content': 'original-encrypted-bytes', 'summary': []}]}


def normalized(payload):
    return normalize_payload(payload, model_alias='gpt-6.3-astra',
        service_model='us.openai.gpt-6.3-astra', output_tokens=24000, reasoning_effort='high')


class CodexProtocolTests(unittest.TestCase):
    def test_client_uses_the_deployment_launcher_without_relaxing_isolation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ['inputs', 'work', 'home', 'ipc']:
                (root / name).mkdir()
            for name in ['codex', 'codex-code-mode-host']:
                (root / name).write_bytes(b'not executed')
            with patch('agent_video_bench.codex_runtime.shutil.which', return_value='/project/tools/bwrap'):
                command = client_command(root / 'codex', root / 'codex-code-mode-host', root, root / 'ipc')
            self.assertEqual(command[0], '/project/tools/bwrap')
            self.assertIn('--unshare-all', command)
            self.assertIn('--clearenv', command)
            with patch('agent_video_bench.codex_runtime.shutil.which', return_value=None), self.assertRaises(Invalid):
                client_command(root / 'codex', root / 'codex-code-mode-host', root, root / 'ipc')

    def test_normalization_preserves_original_context_tools_and_image_bytes(self):
        original = original_payload(); before = copy.deepcopy(original)
        result = normalized(original)
        self.assertEqual(original, before)
        expected_input = copy.deepcopy(original['input'])
        expected_input[1]['content'][0]['detail'] = 'high'
        self.assertEqual(result['input'], expected_input)
        self.assertEqual(result['instructions'], original['instructions'])
        self.assertEqual(result['reasoning'], original['reasoning'])
        self.assertFalse(result['stream']); self.assertFalse(result['parallel_tool_calls'])
        self.assertEqual(result['model'], 'us.openai.gpt-6.3-astra')
        self.assertNotIn('client_metadata', result); self.assertNotIn('prompt_cache_key', result)

    def test_changed_model_stateful_or_wrong_reasoning_requests_are_rejected(self):
        for change in [{'model': 'another-model'}, {'stream': False}, {'store': True},
                {'previous_response_id': 'prior'}, {'background': True},
                {'reasoning': {'effort': 'low'}}, {'input': 'lost-history'}]:
            with self.subTest(change=change), self.assertRaises(Invalid):
                normalized({**original_payload(), **change})

    def test_buffered_sse_keeps_complete_raw_items_usage_and_failure_status(self):
        raw = {'id': 'r1', 'model': 'fixed', 'status': 'completed', 'usage': {'input_tokens': 5, 'output_tokens': 9},
            'output': [{'id': 'reason1', 'type': 'reasoning', 'encrypted_content': 'opaque', 'summary': []},
                {'id': 'call1', 'type': 'custom_tool_call', 'name': 'exec', 'namespace': 'functions',
                 'call_id': 'c1', 'input': 'text(await tools.mcp__avb__submit({}));', 'status': 'completed'},
                {'id': 'msg1', 'type': 'message', 'role': 'assistant', 'status': 'completed',
                 'content': [{'type': 'output_text', 'text': '完成', 'annotations': []}]}]}
        def events(value):
            return [json.loads(line[6:]) for line in b''.join(response_events(value)).decode().splitlines()
                    if line.startswith('data: ')]
        rows = events(raw)
        self.assertEqual([x['sequence_number'] for x in rows], list(range(len(rows))))
        self.assertEqual([x['item'] for x in rows if x['type'] == 'response.output_item.done'], raw['output'])
        self.assertEqual(rows[-1]['response'], raw)
        self.assertEqual(rows[-1]['type'], 'response.completed')
        self.assertEqual(events({**raw, 'status': 'incomplete'})[-1]['type'], 'response.incomplete')
        self.assertEqual(events({**raw, 'status': 'failed'})[-1]['type'], 'response.failed')

    def test_development_allocation_allows_paired_systems_but_not_duplicate_or_formal_work(self):
        plan = {'schema': 'avb.allocation-plan.v1', 'development_only': True,
            'api_cap_usd': 312, 'formal_inputs': 0, 'formal_agent_sessions': 0,
            'formal_input_targets': {}, 'maximum_agent_sessions': 26,
            'shared_development_agent_sessions': 26, 'formal_execution_enabled': False,
            'agent_systems': {'inspect-ai': digest(HARNESS), 'codex-cli': digest(CODEX_HARNESS)}}
        definition = {'sample_sha256': digest('same-input'), 'arm': 'native', 'repeat': 0,
            'source_family': 'same-development-family', 'split': 'discovery-dev', 'task_id': 'V08'}
        entries = [{'mode': 'development', 'trials': [definition], 'agent_system_sha256': value}
                   for value in plan['agent_systems'].values()]
        with tempfile.TemporaryDirectory() as temporary:
            allocation.initialize(Path(temporary) / 'allocation', plan,
                {'approved_by': 'operator', 'reference': 'Zero-call engineering test'})
            allocation._validate_scope(plan, entries)
            with self.assertRaisesRegex(Invalid, 'Duplicate'):
                allocation._validate_scope(plan, [entries[0], entries[0]])
            with self.assertRaisesRegex(Invalid, 'Unknown Agent'):
                allocation._validate_scope(plan, [{**entries[0], 'agent_system_sha256': '0' * 64}])
            with self.assertRaises(LimitReached):
                allocation._validate_scope(plan, [{**entries[0], 'mode': 'formal'}])
            with self.assertRaises(Invalid):
                allocation.initialize(Path(temporary) / 'invalid', {**plan, 'formal_inputs': 1},
                    {'approved_by': 'operator', 'reference': 'Engineering test'})


@unittest.skipUnless(os.environ.get('AVB_TEST_CODEX_BINARY'), 'Set AVB_TEST_CODEX_BINARY to the official test executable')
class OfficialCodexFixtureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='avb-codex-test-')
        self.addCleanup(temporary.cleanup); self.root = Path(temporary.name)
        self.binary = Path(os.environ['AVB_TEST_CODEX_BINARY']).resolve()
        self.environment = patch.dict(os.environ, {'AVB_CODEX_TEST_RUNTIME': str(self.binary)})
        self.environment.start(); self.addCleanup(self.environment.stop)

    def config(self):
        config = demo_config(arms=['native'])
        config.update(agent_system='codex-cli', generation={'reasoning_effort': 'high', 'temperature': None},
            codex_runtime={'binary_env': 'AVB_CODEX_TEST_RUNTIME', 'binary_sha256': file_hash(self.binary),
                'host_sha256': file_hash(self.binary.with_name('codex-code-mode-host')), 'model_alias': 'gpt-6.3-astra'})
        return config

    def test_actual_cli_offline_and_causal_trials_complete_and_resume_without_requests(self):
        root = self.root / 'campaign'
        prepare(root, self.config(), make_samples(self.root / 'data', ['V04', 'V02']))
        result = asyncio.run(run_async(root))
        _, ledger, _ = open_campaign(root)
        rows = ledger.store.jobs(ledger.campaign)
        self.assertEqual([x['state'] for x in rows], ['completed', 'completed'])
        before = ledger.summary()['usage']
        self.assertEqual(before['agent_calls'], 8)
        self.assertEqual(result['real_model_requests'], 0)
        for row in rows:
            trial = root / 'trials' / row['id']
            self.assertTrue((trial / 'submission-seal.json').is_file())
            record = load_json(trial / 'codex/result.json')
            self.assertEqual(record['bridge_error_types'], [])
            self.assertTrue(record['terminated_after_valid_submission'])
        seal(root)
        asyncio.run(run_async(root))
        self.assertEqual(ledger.summary()['usage'], before)

    def test_request_limit_stops_the_client_without_hidden_retry(self):
        config = self.config(); config['limits']['max_requests_per_episode'] = 1
        root = self.root / 'campaign'
        prepare(root, config, make_samples(self.root / 'data', ['V08']))
        asyncio.run(run_async(root))
        _, ledger, _ = open_campaign(root)
        row = ledger.store.jobs(ledger.campaign)[0]
        self.assertEqual(row['state'], 'budget_exhausted')
        self.assertEqual(ledger.summary()['usage']['agent_calls'], 1)
        self.assertEqual(len(ledger.store.attempts(row['id'])), 1)
        asyncio.run(run_async(root))
        self.assertEqual(ledger.summary()['usage']['agent_calls'], 1)

    def test_actual_cli_continues_after_omitting_empty_reasoning_content(self):
        from agent_video_bench.provider import fixture_reply
        def with_reasoning(trial, step):
            raw = fixture_reply(trial, step)
            raw['output'].insert(0, {'id': 'rs_' + ('0' * 31) + str(step), 'type': 'reasoning',
                'summary': [], 'content': [], 'encrypted_content': 'opaque-fixture-' + str(step)})
            return raw
        root = self.root / 'campaign'
        prepare(root, self.config(), make_samples(self.root / 'data', ['V08']))
        with patch('agent_video_bench.provider.fixture_reply', with_reasoning):
            asyncio.run(run_async(root))
        _, ledger, _ = open_campaign(root)
        job = ledger.store.jobs(ledger.campaign)[0]
        self.assertEqual(job['state'], 'completed', job['detail'])
        self.assertEqual(ledger.summary()['usage']['agent_calls'], 4)
        trial = root / 'trials' / job['id']
        second = load_json(trial / 'codex/client-requests/0001.json')
        reasoning = [x for x in second['input'] if x.get('type') == 'reasoning']
        self.assertTrue(reasoning)
        self.assertNotIn('content', reasoning[0])
        self.assertEqual(load_json(trial / 'codex/result.json')['bridge_error_types'], [])

    def test_client_namespace_hides_host_project_home_credentials_and_network(self):
        directory = self.root / 'client'
        prepare_client(directory, binary=self.binary, model_alias='gpt-6.3-astra', prompt='fixture', images=[])
        marker = self.root / 'private-gt-marker'; marker.write_text('private')
        with tempfile.TemporaryDirectory(prefix='avb-test-bridge-') as ipc:
            command = client_command(self.binary, self.binary.with_name('codex-code-mode-host'), directory, ipc)
            command = command[:command.index('--')] + ['--', '/usr/bin/python3', '-I', '-c',
                'import os,socket; from pathlib import Path; '
                f'assert not Path({str(marker)!r}).exists(); '
                'assert not Path("/home/ubuntu").exists(); assert not Path("/data").exists(); '
                'assert not Path("/home/agent/.codex/auth.json").exists(); '
                'assert "AVB_PRIVATE_CREDENTIAL_MARKER" not in os.environ; '
                's=socket.socket(); s.settimeout(.2); assert s.connect_ex(("1.1.1.1",443))!=0; print("isolated")']
            result = subprocess.run(command, capture_output=True, timeout=10,
                env={**os.environ, 'AVB_PRIVATE_CREDENTIAL_MARKER': 'not-a-real-credential'})
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(result.stdout.strip(), b'isolated')

    def test_relaunch_and_frozen_generation_changes_are_rejected(self):
        config = self.config(); config['planned_trials'] = 1
        freeze_identity(config)
        with self.assertRaisesRegex(Invalid, 'high reasoning'):
            freeze_identity({**config, 'generation': {'reasoning_effort': 'low', 'temperature': None}})
        directory = self.root / 'client'
        prepare_client(directory, binary=self.binary, model_alias='gpt-6.3-astra', prompt='fixture', images=[])
        async def refuse(value):
            raise LimitReached('Synthetic admission limit; zero paid requests')
        result = asyncio.run(run_client(directory, binary=self.binary, handler=refuse, seconds=10, submitted=asyncio.Event()))
        self.assertEqual(result['bridge_error_types'], ['LimitReached'])
        with self.assertRaisesRegex(Invalid, 'already launched'):
            asyncio.run(run_client(directory, binary=self.binary, handler=refuse, seconds=10, submitted=asyncio.Event()))


if __name__ == '__main__':
    unittest.main()
