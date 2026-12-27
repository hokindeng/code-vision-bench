"""Real isolated read-only frame access, with no future/GT or writable aliases."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from agent_video_bench.campaign import open_campaign, prepare
from agent_video_bench.common import Invalid, file_hash, load_json
from agent_video_bench.fixtures import demo_config, make_samples
from agent_video_bench.manifest import Sample
from agent_video_bench.trial import CpuPool, Trial


class ReadonlyInputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def trial(self, task):
        path = Path(make_samples(self.root / 'data', [task])[0])
        config = demo_config(arms=['native'])
        config['input_staging'] = 'readonly_frames'
        prepare(self.root / 'campaign', config, [str(path)])
        _, ledger, samples = open_campaign(self.root / 'campaign')
        job = ledger.store.jobs(ledger.campaign)[0]['id']
        ledger.claim(job, 'engineering')
        sample = next(iter(samples.values()))
        return Trial(self.root / 'campaign', ledger, job, 'engineering', sample, CpuPool(1))

    def program(self, trial, causal):
        return '''import json,os
from pathlib import Path
from PIL import Image
root=Path(os.environ['AVB_INPUT']);work=Path(os.environ['AVB_WORK'])
view=json.loads((root/'input.json').read_text())
assert not Path(SOURCE_MANIFEST).exists()
assert not (root.parent/(root.name+'-mounts.json')).exists()
assert len(list((root/'frames').iterdir()))==len(view['frames'])
for frame in view['frames']:
 p=root/frame['path']
 with Image.open(p) as im:assert im.size==(frame['width'],frame['height'])
 try:p.write_bytes(b'forbidden')
 except OSError:pass
 else:raise RuntimeError('source was writable')
if CAUSAL:
 assert len(view['frames'])==1
 frame=view['frames'][0]['index']
 assert view['current_frame']==frame
 assert not (root/'frames'/('%05d.png'%(frame+1))).exists()
 prediction={'box':view['inputs']['initial_box']}
else:
 assert len(view['frames'])==view['frame_count']
 prediction={'count':2.0}
(work/'prediction.json').write_text(json.dumps(prediction))
'''.replace('SOURCE_MANIFEST', repr(str(trial.sample.path))).replace('CAUSAL', repr(causal))

    def test_complete_offline_pixels_are_readonly_and_not_duplicated(self):
        trial = self.trial('V08')
        before = [file_hash(trial.sample.root / f['path']) for f in trial.sample.manifest['frames']]
        result = asyncio.run(trial.invoke('execute', code=self.program(trial, False)))
        self.assertTrue(result['valid'], result)
        self.assertFalse(list((trial.root / 'public-input/frames').iterdir()))
        self.assertEqual(before, [file_hash(trial.sample.root / f['path']) for f in trial.sample.manifest['frames']])
        self.assertEqual(trial.ledger.summary()['usage']['agent_calls'], 0)
        asyncio.run(trial.invoke('submit'))

    def test_complete_causal_prefix_sees_one_frame_and_no_future(self):
        trial = self.trial('V02')
        result = asyncio.run(trial.invoke('execute', code=self.program(trial, True)))
        self.assertTrue(result['valid'], result)
        self.assertEqual(trial.cursor(), 3)
        for index in range(3):
            placeholders = list((trial.root / 'causal' / str(index) / 'input/frames').iterdir())
            self.assertEqual(len(placeholders), 1)
            self.assertEqual(placeholders[0].stat().st_size, 0)
        self.assertEqual(trial.ledger.summary()['usage']['agent_calls'], 0)
        asyncio.run(trial.invoke('submit'))

    def test_extra_or_changed_source_files_never_enter_an_offline_view(self):
        path = Path(make_samples(self.root / 'data', ['V08'])[0])
        sample = Sample(path)
        extra = sample.root / 'frames/private-label.txt'
        extra.write_text('must stay outside')
        with self.assertRaises(Invalid):
            sample.stage_readonly(self.root / 'view')
        extra.unlink()
        (sample.root / sample.manifest['frames'][0]['path']).write_bytes(b'changed')
        with self.assertRaises(Invalid):
            sample.stage_readonly(self.root / 'another-view')


if __name__ == '__main__':
    unittest.main()
