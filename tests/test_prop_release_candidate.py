"""Stable drop leaves the object unbound and blends only the arms."""
import unittest
from unittest.mock import patch
import numpy as np
from mocap.prop_ui import release_at, imported
from mocap.retarget import animation_layers as layers, prop_motion as motion
if __package__:
    from .test_full_body_ik import _rig
else:
    from test_full_body_ik import _rig


class ReleaseCandidateTests(unittest.TestCase):
    def setUp(self):
        self.a = dict(_rig(), frames=28)
        a = self.a
        self.raw = np.tile(np.eye(4), (a['frames'], len(a['names'])+1, 1, 1))
        self.base = dict(version=1, layers=[])
        self.prop = dict(kind='staff', motion='follow', keys=[[0,'right'],[4,'both_right']],
                         diameter_mm=32., length_cm=120., spacing_cm=26.,
                         angles=[0.,15.,0.], offset_cm=[0.]*3, stabilize=False)
        self.original = release_at(self.prop, 12, 28, resting=False)

    def test_preview_fades_local_grip_without_following_the_free_model(self):
        p = dict(self.base, prop=self.original)
        m = self.raw
        with patch.object(layers.contact_lock, 'frames_for', return_value=m):
            fixed = np.stack([layers.preview_frame(v,i,self.a,p) for i,v in enumerate(m)])
            fresh = {k:v for k,v in self.a.items() if not k.startswith('_')}
            with patch('mocap.retarget.prop_drop.release_blend', return_value={}):
                old = np.stack([layers.preview_frame(v,i,fresh,p) for i,v in enumerate(m)])
            np.testing.assert_array_equal(fixed[:12],old[:12])
            np.testing.assert_array_equal(fixed[17:],old[17:])
            for r in ('Root','Hips','Spine','LeftFoot','RightFoot'):
                np.testing.assert_array_equal(fixed[:,self.a['roles'][r]],old[:,self.a['roles'][r]])
            changed = []
            for side in ('Left','Right'):
                r=self.a['roles'][side+'Hand']
                legacy_jump=np.linalg.norm(old[12,r]-old[11,r])
                if legacy_jump > 1e-5:
                    changed.append(r)
                    self.assertLess(np.linalg.norm(fixed[12,r]-fixed[11,r]),legacy_jump*.45)
            self.assertTrue(changed)
            for i in (15,12,17,14,12):
                np.testing.assert_allclose(layers.preview_frame(m[i],i,self.a,p),fixed[i],atol=1e-9)
                np.testing.assert_allclose(motion.transform(fixed[i],i,self.a,p['prop']),
                                           motion.transform(old[i],i,fresh,p['prop']),atol=1e-9)
            np.testing.assert_array_equal(motion.timing(self.a,p['prop'],30.)[12:,:2],0.)
            curves = layers._resolved(m,np.arange(len(m)),self.a,p)
            for i in (12,15,17):
                check=layers._pose(m[i],i,self.a,{k:v[i] for k,v in curves.items()})
                np.testing.assert_allclose(check,fixed[i],atol=1e-8)

    def test_choose_lead_without_automatic_second_hand(self):
        from types import SimpleNamespace
        from mocap.retarget.prop_custom import pack
        cube=np.array([[x,y,z] for y in (-.6,.6) for x,z in [(-.02,-.02),(.02,-.02),(.02,.02),(-.02,.02)]])
        faces=[[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],
               [1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]]
        custom=pack(cube,faces,np.full_like(cube,.6))
        editor=SimpleNamespace(anchors=self.a,fps=30.,n=len(self.raw))
        for keys,wanted in (([[0,'both_left'],[6,'right']],'left'),
                            ([[0,'right'],[9,'both_right']],'right')):
            with patch('mocap.prop_autogrip.capture_grip',return_value=keys):
                got=imported(editor,custom)
                self.assertEqual(got['keys'],[[0,wanted]])


if __name__ == '__main__':
    unittest.main()
