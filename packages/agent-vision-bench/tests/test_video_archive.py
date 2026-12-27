"""A compact video copy must reproduce all original files, including PNG bytes."""
from pathlib import Path
import tempfile
import time
import unittest

import cv2
import numpy as np

from agent_video_bench.common import Invalid, file_hash, load_json, tree_manifest, write_json
from agent_video_bench.protocol_data import prepare_dataset
from agent_video_bench.video_archive import pack, verify
from protocol_fixtures import raw_fixtures


class VideoArchiveTests(unittest.TestCase):
    def fixture(self, root):
        source=root/'source';dataset=root/'dataset';bundle=root/'bundle'
        plan_path,settings=raw_fixtures(source,['V09'])
        path=source/'V09/video.mp4'
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),2.0,(32,24))
        self.assertTrue(writer.isOpened())
        for i in range(5):
            image=np.zeros((24,32,3),dtype=np.uint8);image[2+i:8+i,4:10]=[30,70,180]
            writer.write(image)
        writer.release()
        plan=load_json(plan_path);plan['samples'][0]['rgb']={'kind':'video','file':'V09/video.mp4','expected_frames':5}
        plan['samples'][0]['annotations']['duration_tolerance_s']=0.01
        write_json(plan_path,plan);prepare_dataset(plan_path,source,dataset,settings)
        receipt=pack(dataset,source,bundle,deadline=time.time()+60,reserve_bytes=0)
        return source,dataset,bundle,receipt

    def test_complete_stream_verification_and_independent_full_restore(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);_,dataset,bundle,receipt=self.fixture(root)
            original=tree_manifest(dataset)
            result=verify(bundle,receipt,deadline=time.time()+60)
            self.assertEqual(result['verified_frames'],5)
            self.assertFalse(result['complete_dataset_written'])
            self.assertFalse(receipt['second_device_verified'])
            result=verify(bundle,receipt,deadline=time.time()+60,restore_to=root/'restored')
            self.assertTrue(result['all_original_file_bytes_preserved'])
            self.assertEqual(tree_manifest(root/'restored'),original)
            self.assertEqual(tree_manifest(dataset),original)
            for path in (root/'restored').rglob('*'):
                if path.is_file():
                    self.assertNotEqual(path.stat().st_ino,(dataset/path.relative_to(root/'restored')).stat().st_ino)
            with self.assertRaises(Invalid):
                verify(bundle,receipt,deadline=time.time()+60,restore_to=root/'restored')

    def test_changed_media_metadata_decoder_and_expected_pixels_are_rejected(self):
        for case in ['source','metadata','decoder','pixels','omitted_frame']:
            with self.subTest(case=case),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);_,_,bundle,receipt=self.fixture(root)
                manifest=load_json(bundle/'manifest.json')
                if case=='source':
                    path=bundle/next(iter(manifest['media_files']));path.write_bytes(b'changed source')
                elif case=='metadata':
                    path=bundle/'metadata/private/annotations.json';path.write_bytes(b'{}')
                else:
                    if case=='decoder':manifest['decoder']['pillow']='changed'
                    elif case=='pixels':next(iter(manifest['frame_files'].values()))['sha256']='0'*64
                    else:manifest['frame_files'].pop(next(iter(manifest['frame_files'])))
                    write_json(bundle/'manifest.json',manifest)
                    receipt={**receipt,'manifest_sha256':file_hash(bundle/'manifest.json')}
                    write_json(bundle/'receipt.json',receipt)
                with self.assertRaises(Invalid):verify(bundle,receipt,deadline=time.time()+60)


if __name__=='__main__':unittest.main()
