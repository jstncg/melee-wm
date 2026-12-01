import io
import json
import tarfile
import unittest
from clip_sequence import read_sequence

class ClipSequenceTests(unittest.TestCase):
    def archive(self, chunks):
        buf=io.BytesIO()
        with tarfile.open(fileobj=buf, mode='w') as t:
            for c in chunks:
                stem=f'g00001_c{c:05d}'
                values={'.meta.json':json.dumps({'match_id':'g00001','chunk':c,'players':[1,2],'stage':31}).encode(),
                        '.p0.mp4':bytes([c]),'.p0.jsonl':b'{}\n'*240}
                for suffix,data in values.items():
                    info=tarfile.TarInfo(stem+suffix);info.size=len(data);t.addfile(info,io.BytesIO(data))
        buf.seek(0)
        return tarfile.open(fileobj=buf)
    def test_consecutive_chunks_keep_video_and_actions_in_order(self):
        with self.archive([10,11,12]) as t:
            videos, actions, stems=read_sequence(t,'g00001',10,3)
        self.assertEqual(videos,[bytes([10]),bytes([11]),bytes([12])])
        self.assertEqual(len(actions),720)
        self.assertEqual(stems[-1],'g00001_c00012')
    def test_missing_chunk_is_rejected_instead_of_repeated(self):
        with self.archive([10,12]) as t:
            with self.assertRaises((KeyError,ValueError)):
                read_sequence(t,'g00001',10,3)

if __name__=='__main__':unittest.main()
