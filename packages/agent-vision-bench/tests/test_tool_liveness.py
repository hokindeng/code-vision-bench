"""Slow real tool bookkeeping must not expire another active trial's lease."""
import asyncio
from contextlib import suppress
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from agent_video_bench.campaign import open_campaign, prepare
from agent_video_bench.common import NeedsReview
from agent_video_bench.fixtures import demo_config, make_samples
from agent_video_bench.trial import CpuPool, Trial, run_trusted_io

PROGRAM = '''import json,os
from pathlib import Path
from PIL import Image
inputs=Path(os.environ['AVB_INPUT']);work=Path(os.environ['AVB_WORK'])
record=json.loads((inputs/'input.json').read_text())
(work/'prediction.json').write_text(json.dumps({'box':record['inputs']['initial_box']}))
Image.new('RGB',(4,4)).save(work/'preview.png')
'''


class ToolLivenessTests(unittest.TestCase):
    def exercise_slow_tool(self, operation):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = demo_config(arms=['native', 'one_pass'])
            config['limits']['lease_seconds'] = 3
            prepare(root / 'campaign', config, make_samples(root / 'data', ['V02']))
            _, ledger, samples = open_campaign(root / 'campaign')
            jobs = {json.loads(row['definition'])['arm']: row['id']
                    for row in ledger.store.jobs(ledger.campaign)}
            for job in jobs.values():
                self.assertTrue(ledger.claim(job, 'test'))
            trial = Trial(root / 'campaign', ledger, jobs['native'], 'test',
                          next(iter(samples.values())), CpuPool(1))
            trial.initial_message()
            result = asyncio.run(trial.invoke('execute', code=PROGRAM))
            self.assertTrue(result['valid'])
            if operation == 'cached_execute':
                trial = Trial(root / 'campaign', ledger, jobs['native'], 'test',
                              trial.sample, CpuPool(1))
            original_cursor = trial.cursor
            cursor_started = threading.Event()
            def slow_cursor():
                cursor_started.set()
                time.sleep(3.4)  # Longer than the real test lease, not a mock clock.
                return original_cursor()

            async def run():
                stop = threading.Event()
                failures, renewed = [], []
                async def heartbeat():
                    while not stop.is_set():
                        for job in jobs.values():
                            renewed.append(await run_trusted_io(ledger.heartbeat, job, 'test'))
                        await asyncio.sleep(.15)
                def active_sibling():
                    while not stop.wait(.05):
                        try:
                            ledger.check_active(jobs['one_pass'], 'test')
                        except NeedsReview as error:
                            failures.append(str(error))
                            return
                pulse = asyncio.create_task(heartbeat())
                sibling = asyncio.create_task(asyncio.to_thread(active_sibling))
                await asyncio.sleep(.2)
                try:
                    with patch.object(trial, 'cursor', side_effect=slow_cursor):
                        if operation == 'view_files':
                            answer = await trial.invoke('view_files', paths=['preview.png'])
                            self.assertEqual(len(answer['images']), 1)
                        elif operation == 'submit':
                            answer = await trial.invoke('submit')
                            self.assertTrue(answer['submitted'])
                        else:
                            answer = await trial.invoke('execute', code=PROGRAM)
                            self.assertTrue(answer['valid'])
                    self.assertTrue(cursor_started.is_set())
                    self.assertGreater(len(renewed), 10)
                    self.assertTrue(all(renewed))
                    self.assertEqual(failures, [])
                    for job in jobs.values():
                        ledger.check_active(job, 'test')
                    with self.assertRaisesRegex(NeedsReview, 'lease was lost'):
                        ledger.check_active(jobs['one_pass'], 'different-owner')
                    self.assertFalse(ledger.blocked())
                    self.assertEqual(ledger.summary()['usage']['agent_calls'], 0)
                finally:
                    stop.set()
                    await sibling
                    pulse.cancel()
                    with suppress(asyncio.CancelledError):
                        await pulse
            asyncio.run(run())

    def test_slow_preview_keeps_parallel_trial_lease_alive(self):
        self.exercise_slow_tool('view_files')

    def test_slow_submission_keeps_parallel_trial_lease_alive(self):
        self.exercise_slow_tool('submit')

    def test_slow_cached_execution_verification_keeps_parallel_trial_alive(self):
        self.exercise_slow_tool('cached_execute')

    def test_cancellation_waits_for_original_writer_to_finish(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'written'
            started, release = threading.Event(), threading.Event()
            def writer():
                started.set()
                if not release.wait(5):
                    raise TimeoutError('Test writer was not released')
                marker.write_bytes(b'original operation')
            async def run():
                pending = asyncio.create_task(run_trusted_io(writer))
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 2))
                    pending.cancel()
                    await asyncio.sleep(.05)
                    self.assertFalse(pending.done())
                    self.assertFalse(marker.exists())
                finally:
                    release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await pending
                self.assertEqual(marker.read_bytes(), b'original operation')
            asyncio.run(run())


if __name__ == '__main__':
    unittest.main()
