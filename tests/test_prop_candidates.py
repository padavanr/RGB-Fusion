"""Hand-conditioned line candidates on synthetic anonymous footage."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from mocap.prop_candidates import candidates


class CandidateTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.count = 14

    def render(self, shape, reverse=False, occluded=False):
        w,h = 360,260
        archive = self.path / 'rgb_fusion.npz'
        video = self.path / 'input.mp4'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 30., (w,h))
        self.assertTrue(writer.isOpened())
        hands = np.ones((self.count,2,21,3), np.float32)
        body = np.ones((self.count,12,3), np.float32)
        boxes = np.tile([5,1,240,259], (self.count,1))
        observed = np.full(self.count, not occluded)
        try:
            for i in range(self.count):
                img = np.full((h,w,3), 200, np.uint8)
                x,y = 177+i,160-i
                delta = {'long':(-48,9), 'blade':(-9,22)}.get(shape, (-2,2))
                for j,p in enumerate([(x,y), (x+delta[0], y+delta[1])]):
                    hands[i,j,:,:2] = p
                    hands[i,j,0,:2] -= [14,0]
                    body[i,j+2,:2] = np.array(p)-[38,18]
                    cv2.circle(img, p, 7, (136,128,116), -1)
                if shape == 'long':
                    cv2.rectangle(img, (x-90,y-7), (x+63,y-1), (12,12,12), -1)
                    cv2.circle(img, (x,y), 8, (136,128,116), -1)
                elif shape == 'blade':
                    cv2.line(img, (x,y), (x+43,y-119), (12,12,12), 4, cv2.LINE_AA)
                elif shape in ('short','brief') and (shape == 'short' or i == 7):
                    cv2.rectangle(img, (x-4,y-8), (x+23,y-3), (12,12,12), -1)
                elif shape == 'grid':
                    img[::16] = 50
                    img[:,::16] = 50
                elif shape == 'horizon':
                    img[:153] = 55
                if reverse:
                    img = cv2.flip(img,1)
                    hands[i,:,:,0] = w-1-hands[i,:,:,0]
                    body[i,:,0] = w-1-body[i,:,0]
                    boxes[i,[0,2]] = w-1-boxes[i,[2,0]]
                writer.write(img)
        finally:
            writer.release()
        np.savez(archive, hands=hands, boxes=boxes, body=body, observed=observed)

    def test_detect_at_hand_in_both_directions(self):
        for shape,kind in [('short','pistol'),('long','rifle'),('blade','sword')]:
            for reverse in [False,True]:
                with self.subTest(shape=shape,reverse=reverse):
                    self.render(shape, reverse)
                    progress = []
                    rows = candidates(self.path, self.count, lambda d,t: progress.append((d,t)))
                    self.assertEqual(progress, [(i,self.count) for i in range(self.count+1)])
                    self.assertGreaterEqual(len(rows),2)
                    for frame,label,confidence,axis in rows:
                        self.assertEqual(label,kind)
                        self.assertTrue(0 <= frame < self.count)
                        self.assertTrue(.69 <= confidence <= 1.)
                        self.assertTrue(all(0 <= z <= 1 for z in axis))
                        self.assertEqual(axis[0]>axis[2],reverse)
                        if shape=='blade':
                            self.assertLess(axis[3],axis[1]-.30)

    def test_empty_hands_distractors_and_single_frame_do_not_propose(self):
        for shape in ('none','horizon','brief','grid'):
            with self.subTest(shape=shape):
                self.render(shape)
                self.assertEqual(candidates(self.path,self.count),[])

    def test_requires_observed_actor_and_matching_counts(self):
        self.render('long',occluded=True)
        self.assertEqual(candidates(self.path,self.count),[])
        self.assertEqual(candidates(self.path,self.count+1),[])
        np.savez(self.path/'rgb_fusion.npz',hands=np.ones((self.count,2,21,2)))
        self.assertEqual(candidates(self.path,self.count),[])
        (self.path/'rgb_fusion.npz').write_bytes(b'bad')
        self.assertEqual(candidates(self.path,self.count),[])

    def test_cancellation_releases_reader(self):
        self.render('long')

        def stop(done,total):
            if done==2:
                raise InterruptedError()

        with self.assertRaises(InterruptedError):
            candidates(self.path,self.count,stop)
        (self.path/'input.mp4').unlink()
        self.assertEqual(candidates(self.path,self.count),[])
