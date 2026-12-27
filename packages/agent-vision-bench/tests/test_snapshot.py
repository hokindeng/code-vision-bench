"""Verify independent archive bytes rather than only a successful transfer."""
import io
from pathlib import Path
import tarfile
import sqlite3
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

from agent_video_bench.common import Invalid, digest, file_hash, load_json, write_json
from agent_video_bench.snapshot import pack, receive, restore, verify


class EvidenceSnapshotTests(unittest.TestCase):
    def fixture(self, root):
        source = root / 'source'; source.mkdir()
        (source / 'prediction.json').write_bytes(b'{"count":7}\n')
        (source / 'original-prediction.json').write_bytes(b'{"count":7}\n')
        (source / 'receipt.json').write_bytes(b'{"paid_requests":1}\n')
        receipt = pack(source, ['prediction.json', 'original-prediction.json', 'receipt.json'], root / 'snapshot',
                       identity=digest('synthetic evidence'), maximum_bytes=1024, reserve_bytes=0, deadline=time.time()+10)
        return source, root / 'snapshot/evidence.tar.gz', receipt

    def test_complete_deduplicated_archive_survives_source_removal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source, archive, receipt = self.fixture(root)
            self.assertEqual(receipt['files'], 3)
            self.assertEqual(receipt['unique_objects'], 2)
            self.assertFalse(receipt['second_device_verified'])
            for path in source.iterdir(): path.unlink()
            result = verify(archive, receipt)
            self.assertEqual(result['verified_files'], 3)
            self.assertEqual(result['verified_objects'], 2)
            restored = restore(archive, receipt, root / 'restored')
            self.assertEqual(restored['restored_files'], 3)
            self.assertTrue(all(p.stat().st_nlink == 1 for p in (root / 'restored').iterdir()))
            self.assertEqual((root / 'restored/prediction.json').read_bytes(), b'{"count":7}\n')
            with self.assertRaises(Invalid):
                restore(archive, receipt, root / 'restored')

    def test_transfer_corruption_missing_object_and_symlink_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); _, archive, receipt = self.fixture(root)
            damaged = root / 'damaged.gz'; damaged.write_bytes(archive.read_bytes()[:-8])
            with self.assertRaisesRegex(Invalid, 'archive identity'):
                verify(damaged, receipt)
            with tarfile.open(archive) as tar:
                records = [(m.name, tar.extractfile(m).read()) for m in tar]
            for kind in ['missing', 'symlink', 'changed_object']:
                changed = root / (kind + '.tar.gz')
                with tarfile.open(changed, 'w:gz') as tar:
                    for index, (name, raw) in enumerate(records):
                        if index == 1 and kind == 'missing': continue
                        info = tarfile.TarInfo(name); info.size = len(raw)
                        if index == 1 and kind == 'symlink':
                            info.type = tarfile.SYMTYPE; info.linkname = '/outside'; info.size = 0
                        if index == 1 and kind == 'changed_object': raw = b'x' * len(raw)
                        tar.addfile(info, io.BytesIO(raw))
                forged_transport = {**receipt, 'archive_sha256': file_hash(changed), 'archive_bytes': changed.stat().st_size}
                with self.subTest(kind=kind), self.assertRaises(Invalid):
                    verify(changed, forged_transport)

    def test_live_database_and_overlapping_or_escaped_paths_cannot_be_packed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root / 'source'; source.mkdir()
            (source / 'state.sqlite3').write_bytes(b'live-ledger-fixture')
            (source / 'file').write_bytes(b'fixture')
            (source / 'link').symlink_to(source / 'file')
            for entries in [['state.sqlite3'], ['../outside'], ['link']]:
                with self.subTest(entries=entries), self.assertRaises(Invalid):
                    pack(source, entries, root / 'bad', identity=digest('test'), maximum_bytes=1024,
                         reserve_bytes=0, deadline=time.time()+10)

    def test_closed_directory_snapshot_keeps_database_and_rejects_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root / 'source'; closed = source / 'closed'; closed.mkdir(parents=True)
            with sqlite3.connect(closed / 'state.sqlite3') as connection:
                connection.execute('create table evidence (n integer)')
                connection.execute('insert into evidence values (1)')
            prior = closed / 'accounting/prior-state.sqlite3'; prior.parent.mkdir()
            shutil.copyfile(closed / 'state.sqlite3', prior)
            write_json(closed / 'backup-manifest.json', {'files': {name: {
                'sha256': file_hash(closed / name), 'bytes': (closed / name).stat().st_size}
                for name in ['state.sqlite3', 'accounting/prior-state.sqlite3']}})
            receipt = pack(source, ['closed'], root / 'snapshot', identity=digest('fixture'),
                           maximum_bytes=32768, reserve_bytes=0, deadline=time.time()+10)
            self.assertEqual(verify(root / 'snapshot/evidence.tar.gz', receipt)['verified_files'], 3)
            with self.assertRaisesRegex(Invalid, 'Overlapping'):
                pack(source, ['closed', 'closed/state.sqlite3'], root / 'overlap', identity=digest('fixture'),
                     maximum_bytes=32768, reserve_bytes=0, deadline=time.time()+10)

    def test_interrupted_transfer_resumes_original_bytes_and_rejects_changed_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); _, archive, receipt = self.fixture(root)
            raw = archive.read_bytes(); calls = []; deadline = time.time()+30
            destination = root / 'independent'
            def interrupted(offset, count):
                calls.append(offset)
                if offset >= 128:
                    raise ConnectionError('transport interrupted; no model operation')
                return raw[offset:offset+count]
            with self.assertRaises(ConnectionError):
                receive(receipt, destination, interrupted, reserve_bytes=0, deadline=deadline, chunk_bytes=64)
            partial = destination / 'evidence.tar.gz.partial'
            self.assertFalse((destination / 'evidence.tar.gz').exists())
            self.assertEqual(partial.stat().st_size, 128)
            partial.write_bytes(b'x' + partial.read_bytes()[1:])
            with self.assertRaisesRegex(Invalid, 'acknowledged'):
                receive(receipt, destination, interrupted, reserve_bytes=0, deadline=deadline, chunk_bytes=64)
            partial.write_bytes(raw[:128] + b'unacknowledged tail')
            resumed = []
            def original(offset, count):
                resumed.append(offset); return raw[offset:offset+count]
            result = receive(receipt, destination, original, reserve_bytes=0, deadline=deadline, chunk_bytes=64)
            self.assertEqual(resumed[0], 128)
            self.assertEqual(result['verified_files'], 3)
            self.assertEqual((destination / 'evidence.tar.gz').read_bytes(), raw)
            self.assertEqual(len(list(destination.glob('interrupted-tail-*.bin'))), 1)
            def no_read(*args):
                raise AssertionError('Verified complete copy must be reused')
            self.assertEqual(receive(receipt, destination, no_read, reserve_bytes=0,
                                     deadline=deadline, chunk_bytes=64), result)

    def test_operating_extension_preserves_expired_intent_and_resumes_only_missing_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); _, archive, receipt = self.fixture(root)
            raw = archive.read_bytes(); destination = root / 'copy'; started = time.time(); deadline = started + 10
            def interrupted(offset, count):
                if offset >= 128: raise ConnectionError('read-only interruption')
                return raw[offset:offset+count]
            with self.assertRaises(ConnectionError):
                receive(receipt, destination, interrupted, reserve_bytes=0, deadline=deadline, chunk_bytes=64)
            identity = file_hash(destination / 'transfer-intent.json')
            window = {'schema': 'avb.evidence-operating-window.v1', 'approved_by': 'operator',
                'authorization_reference': 'Synthetic explicit operating delegation',
                'transfer_intent_sha256': digest(load_json(destination / 'transfer-intent.json')),
                'original_deadline_epoch': deadline, 'deadline_epoch': started + 60,
                'allocation_deadline_epoch': started + 100}
            reads = []
            def resumed(offset, count):
                reads.append(offset); return raw[offset:offset+count]
            with patch('agent_video_bench.snapshot.time.time', return_value=started + 20):
                with self.assertRaisesRegex(Invalid, 'future finite'):
                    receive(receipt, destination, resumed, reserve_bytes=0, deadline=deadline, chunk_bytes=64)
                result = receive(receipt, destination, resumed, reserve_bytes=0, deadline=deadline,
                                 chunk_bytes=64, operating_window=window)
            self.assertEqual(reads[0], 128)
            self.assertEqual(file_hash(destination / 'transfer-intent.json'), identity)
            self.assertEqual((destination / 'evidence.tar.gz').read_bytes(), raw)
            self.assertEqual(load_json(destination / 'operating-window.json'), window)
            self.assertEqual(result['verified_files'], 3)

    def test_operating_extension_cannot_change_archive_identity_or_exceed_original_allocation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); _, archive, receipt = self.fixture(root)
            destination = root / 'copy'; now = time.time(); deadline = now + 10
            with self.assertRaises(ConnectionError):
                receive(receipt, destination, lambda *_: (_ for _ in ()).throw(ConnectionError()),
                        reserve_bytes=0, deadline=deadline, chunk_bytes=64)
            window = {'schema': 'avb.evidence-operating-window.v1', 'approved_by': 'operator',
                'authorization_reference': 'Synthetic explicit operating delegation',
                'transfer_intent_sha256': digest(load_json(destination / 'transfer-intent.json')),
                'original_deadline_epoch': deadline, 'deadline_epoch': now + 60,
                'allocation_deadline_epoch': now + 100}
            def no_read(*_): raise AssertionError('Rejected change must not read any bytes')
            for change in [{'transfer_intent_sha256': '0' * 64}, {'authorization_reference': ''},
                           {'deadline_epoch': now + 101}, {'original_deadline_epoch': now + 1}]:
                with self.subTest(change=change), self.assertRaises(Invalid):
                    receive(receipt, destination, no_read, reserve_bytes=0, deadline=deadline,
                            chunk_bytes=64, operating_window={**window, **change})
            self.assertFalse((destination / 'operating-window.json').exists())
