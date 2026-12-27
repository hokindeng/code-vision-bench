"""A corrected preparation reuses completed inputs without hiding old identities."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_video_bench.common import Invalid, digest, file_hash, load_json, tree_manifest, write_json
from agent_video_bench.protocol_data import SampleConverter, prepare_dataset
from protocol_fixtures import raw_fixtures


class DatasetReuseTests(unittest.TestCase):
    def test_completed_sample_reused_without_decoder_and_prior_artifacts_retained(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source';old=root/'old';new=root/'new'
            plan,settings=raw_fixtures(source,['V02'])
            prepare_dataset(plan,source,old,settings)
            prior=tree_manifest(old);lock=load_json(old/'preparation-lock.json')
            name=lock['plan']['samples'][0]['id']
            reuse={'schema':'avb.dataset-reuse.v1','dataset':str(old),'preparation_sha256':digest(lock),
                'receipts':{name:file_hash(old/'private'/(name+'.receipt.json'))}}
            with patch('agent_video_bench.protocol_data.prepare_rgb',side_effect=AssertionError('No re-decode')):
                prepare_dataset(plan,source,new,settings,reuse=reuse)
                before=tree_manifest(new)
                prepare_dataset(plan,source,new,settings,reuse=reuse)
                self.assertEqual(before,tree_manifest(new))
            self.assertEqual(prior,tree_manifest(old))
            self.assertEqual(tree_manifest(old/'public'),tree_manifest(new/'public'))
            receipt=load_json(new/'private'/(name+'.receipt.json'))
            self.assertEqual(receipt['reused_original']['receipt_sha256'],reuse['receipts'][name])
            self.assertFalse(receipt['reused_original']['conversion_reexecuted'])
            self.assertNotEqual(receipt['preparation_sha256'],digest(lock))

    def test_changed_recipe_raw_source_or_receipt_cannot_be_adopted(self):
        for case in ['recipe','source','receipt']:
            with self.subTest(case=case),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);source=root/'source';old=root/'old'
                plan,settings=raw_fixtures(source,['V02']);prepare_dataset(plan,source,old,settings)
                lock=load_json(old/'preparation-lock.json');name=lock['plan']['samples'][0]['id']
                receipt=old/'private'/(name+'.receipt.json')
                reuse={'schema':'avb.dataset-reuse.v1','dataset':str(old),'preparation_sha256':digest(lock),
                    'receipts':{name:file_hash(receipt)}}
                if case=='recipe':
                    value=load_json(plan);value['samples'][0]['source_family']='changed';write_json(plan,value)
                elif case=='receipt':
                    value=load_json(receipt);value['frames']+=1;write_json(receipt,value)
                else:
                    target=next((source/'V02/rgb').glob('*.png'));target.write_bytes(b'changed')
                with self.assertRaises(Invalid):prepare_dataset(plan,source,root/'new',settings,reuse=reuse)
                self.assertFalse((root/'new/dataset-seal.json').exists())


class QVTimelineTests(unittest.TestCase):
    def converter(self,duration,annotation_duration,last_timestamp,**extra):
        row={'qid':1,'vid':'fixed-source','duration':annotation_duration,'query':'Find the action.',
             'relevant_windows':[[1,2]]}
        class Source:
            def text(self,name):return __import__('json').dumps(row)
        recipe={'id':'qv-fixed','task_id':'V09','annotations':{'jsonl':'source.jsonl','qid':1,
            'video_id':'fixed-source','duration_tolerance_s':0.3,**extra}}
        return SampleConverter(Source(),None,recipe,[{'timestamp_s':0},{'timestamp_s':last_timestamp}],[],duration,{})

    def test_explicit_complete_timeline_keeps_last_frame_and_original_gt(self):
        for media,annotation,last in [(143.776967,144,143.7436),(130.28,130,130.24)]:
            with self.subTest(media=media):
                converter=self.converter(media,annotation,last,duration_policy='complete-media-and-annotation',expected_media_duration_s=media)
                inputs=converter.V09()
                self.assertEqual(inputs['duration_s'],max(media,annotation))
                self.assertGreater(inputs['duration_s'],last)
                self.assertEqual(converter.payload['relevant_windows'],[[1,2]])
                self.assertEqual(converter.payload['timeline']['official_annotation_duration_s'],annotation)
        legacy=self.converter(150.02,150,149.98)
        self.assertEqual(legacy.V09()['duration_s'],150)
        self.assertNotIn('timeline',legacy.payload)

    def test_unreviewed_duration_and_truncated_timeline_are_rejected(self):
        for media,expected,last in [(130.28,130.0,130.24),(130.28,130.28,130.28),(131,131,130.9)]:
            with self.subTest(media=media,expected=expected,last=last):
                converter=self.converter(media,130,last,duration_policy='complete-media-and-annotation',expected_media_duration_s=expected)
                with self.assertRaises(Invalid):converter.V09()


if __name__=='__main__':unittest.main()
