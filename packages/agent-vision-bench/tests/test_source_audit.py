"""Source leakage and rescaled duplicate inputs are reviewed before inference."""
import copy
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
from PIL import Image

from agent_video_bench.common import file_hash,load_json,write_json
from agent_video_bench.fixtures import make_samples
from agent_video_bench.source_audit import audit


class SourceAuditTests(unittest.TestCase):
    def fixture(self,root):
        dev=Path(make_samples(root/'dev',['V08'])[0]);original=load_json(dev)
        # Nonuniform frames let the perceptual check independently find a
        # rescaled copy, whose encoded SHA256 differs from the original.
        rng=np.random.default_rng(42)
        for frame in original['frames']:
            raw=rng.integers(0,256,(48,64,3),dtype=np.uint8)
            image=Image.fromarray(raw).resize((frame['width'],frame['height']),Image.Resampling.LANCZOS)
            image.save(dev.parent/frame['path']);frame['sha256']=file_hash(dev.parent/frame['path'])
        write_json(dev,original)
        formal=root/'formal';formal.mkdir();value=copy.deepcopy(original)
        value.update(id='formal-duplicate',split='sealed-confirmation',source_family='different-name')
        for frame in value['frames']:
            source=dev.parent/frame['path'];dest=formal/frame['path'];dest.parent.mkdir(exist_ok=True)
            with Image.open(source) as image:image.resize((frame['width']*2,frame['height']*2),Image.Resampling.NEAREST).save(dest)
            frame['width']*=2;frame['height']*=2;frame['sha256']=file_hash(dest)
        write_json(formal/'sample.json',value)
        plan={'schema':'avb.source-audit-plan.v1','formal_samples':[str(formal/'sample.json')],
            'development_samples':[str(dev)],'exposed_source_families':[],
            'source_selection_sha256':'0'*64,'maximum_perceptual_frames':32,'perceptual_hamming_max':3,
            'thumbnail_rmse_max':4,'minimum_temporal_matches':2,'minimum_span_fraction':0.2,'deadline_epoch':time.time()+30}
        return plan,formal/'sample.json'

    def test_declared_exposure_is_rejected_and_official_audit_is_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);plan,formal=self.fixture(root)
            value=load_json(formal);value['source_family']=load_json(plan['development_samples'][0])['source_family'];write_json(formal,value)
            first=audit(plan,root/'first');self.assertFalse(first['passed'])
            self.assertEqual(len(first['confirmation_exposed_family_conflicts']),1)
            value['split']='official-audit';write_json(formal,value)
            second=audit(plan,root/'second');self.assertTrue(second['passed'])

    def test_rescaled_duplicate_requires_review_without_reading_any_gt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);plan,_=self.fixture(root)
            result=audit(plan,root/'audit')
            self.assertFalse(result['passed']);self.assertEqual(len(result['unresolved_duplicate_candidates']),1)
            match=result['unresolved_duplicate_candidates'][0]
            self.assertEqual(match['distinct_exact_frame_hashes'],0)
            self.assertTrue(match['temporal_coverage_match'])
            self.assertFalse(result['quality_used_for_selection'])


if __name__=='__main__':unittest.main()
