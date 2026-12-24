"""MAMMA CFR sampling contract; CPU, synthetic silent video only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import subprocess
import numpy as np
from mocap import video
from mocap import mamma_sampling as s


class CameraSamplingTests(TestCase):
    def test_exact_half_up_and_clamp_all_rates(self):
        for rate in s.RATES:
            step=s.CLOCK//rate
            for index in range(1,8):
                boundary=index*step-step//2
                self.assertEqual(s.nearest_index(rate,boundary-1,10),index-1)
                self.assertEqual(s.nearest_index(rate,boundary,10),index)
                self.assertEqual(s.nearest_index(rate,boundary+1,10),index)
            self.assertEqual(s.nearest_index(rate,-step,10),0)
            self.assertEqual(s.nearest_index(rate,100*step,10),9)

    def test_source_timebase_and_edit_list_tail(self):
        # A truncated end packet in an edit list is NOT VFR when decoded
        # presentation timestamps and the stream's full duration agree.
        m=dict(fps=25.,frames=20,duration=.8)
        points=[i/25 for i in range(20)]
        with patch.object(video,'_probe_header',return_value=({'time_base':'1/60000'},{})),\
             patch.object(video,'_probe_frames',return_value=(.025,points,.775)):
            self.assertEqual(s.verify_cfr(Path('synthetic.mp4'),m),25)

    def test_vfr_with_same_nominal_rate_refuses(self):
        points=[i/25+(.01 if i%2 else 0) for i in range(20)]
        with patch.object(video,'_probe_header',return_value=({'time_base':'1/60000'},{})),\
             patch.object(video,'_probe_frames',return_value=(0.,points,.8)):
            self.assertIsNone(s.verify_cfr(Path('synthetic.mp4'),dict(fps=25.,frames=20,duration=.8)))

    def test_unsupported_or_unbounded_input_uses_legacy(self):
        for rate,count in ((23.976,20),(29.97,20),(120.,20),(25.,6001)):
            with patch.object(video,'_probe_frames',side_effect=AssertionError('must not probe')):
                self.assertIsNone(s.verify_cfr(Path('synthetic.mp4'),dict(fps=rate,frames=count,duration=count/rate)))


class CameraSamplingDecodedTests(TestCase):
    def test_real_ffmpeg_indices_trim_and_last_frame(self):
        import cv2
        try:ffmpeg=video.executable('ffmpeg')
        except RuntimeError:self.skipTest('ffmpeg unavailable')
        with TemporaryDirectory(prefix='mamma-cfr-test-') as tmp:
            d=Path(tmp)
            for rate in s.RATES:
                raw=d/f'raw{rate}.avi'
                writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'MJPG'),float(rate),(96,64))
                self.assertTrue(writer.isOpened())
                count=24
                # Binary-coded source IDs can be recovered after MP4 encoding.
                for i in range(count):
                    img=np.full((64,96,3),32,np.uint8)
                    for bit in range(5):img[12:52,5+18*bit:15+18*bit]=220 if i>>bit&1 else 28
                    writer.write(img)
                writer.release()
                last=count*s.CLOCK//rate
                # Case: fractional half tie not on common tick; and a tail
                # range that reaches the final available source frame.
                for start in (s.CLOCK//rate//2,last-4*s.CLOCK//30):
                    target=d/f'{rate}-{start}.mp4'
                    filter=s.ffmpeg_nearest_filter(rate,start/s.CLOCK)+'scale=96:64'
                    subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-i',str(raw),'-map','0:v:0','-an','-vf',filter,
                                    '-frames:v','4','-c:v','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p','-threads','2',str(target)],
                                   check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    cap=cv2.VideoCapture(str(target));ids=[]
                    try:
                        while True:
                            ok,img=cap.read()
                            if not ok:break
                            ids.append(sum(int(float(img[32,10+18*bit].mean())>120)<<bit for bit in range(5)))
                    finally:cap.release()
                    self.assertEqual(ids,[s.nearest_index(rate,start+i*(s.CLOCK//30),count) for i in range(4)],(rate,start,ids))
