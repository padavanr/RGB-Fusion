"""Only a fresh Fusion bake can acquire an independently verified prop."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mocap.prop_retarget import automatic
from mocap.retarget import layer_profile


class RetargetPropTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        for name in ('input.mp4','rgb_fusion.npz'):
            (self.path/name).touch()
        self.receipt = dict(frames=30,fps=30.)
        self.profile = dict(version=1,layers=[dict(name='Pulse Auto',weight=1.,mute=False,
                                                    keys={'Root':[[3,.125,0.,0.]]})])
        self.anchors = dict(roles={'Root':0})
        axis = [.25,.5,.75,.5]
        self.rows = [(f,'sword',.93,axis) for f in (2,9,16,24)]
        samples = [[*axis,.8,1.,0.,0.,0.,0.,1.,0.,0.,0.] for _ in range(30)]
        self.prop = dict(kind='sword',motion='video',keys=[[0,'right']],length_cm=120.,
                         diameter_mm=32.,spacing_cm=16.,offset_cm=[0.]*3,angles=[0.]*3,
                         track=dict(version=1,size=[640,480],marks=[[2,*axis],[24,*axis]],
                                    automatic=[2,24],samples=samples))
        self.logs = []

    def run_auto(self, take=None, cancel=None):
        return automatic(self.path,take or {},self.receipt,self.anchors,self.profile,
                         self.logs.append,cancel=cancel)

    def test_thin_prop_screen_needs_independent_spatial_confirmation(self):
        import numpy as np
        points = [(i,1,np.array([300.,240.])) for i in (0,5,10,15,20)]
        with patch('mocap.prop_candidates.candidates',return_value=[]), \
                patch('mocap.prop_probe.probe',return_value=points), \
                patch('mocap.prop_auto.analyse',return_value=(self.prop,'SAM 3.1')):
            self.assertTrue(self.run_auto()[1]['applied'])
            for _,_,xy in points:
                xy[1] = 45.
            self.assertFalse(self.run_auto()[1]['applied'])

    def test_short_terminal_gap_preserves_tilt_only_after_a_clear_edge_exit(self):
        import numpy as np
        from mocap.prop_auto import _terminal_axis
        from mocap.retarget.prop_observation import adjust
        prop = dict(self.prop,kind='rifle')
        for i,sample in enumerate(prop['track']['samples']):
            sample[4] = float(i<24)
        _terminal_axis(prop,30.)
        self.assertNotIn('edge_hold',prop)
        for row in prop['track']['samples']:
            row[2] = .999
        _terminal_axis(prop,30.)
        self.assertEqual(prop['edge_hold'],23)
        for i in (29,23,26,22):
            turn,_ = adjust(prop,i,np.eye(3)[:,[2,0,1]],2)
            np.testing.assert_allclose(turn[:,2],[1,0,0],atol=1.e-6)

    def test_steady_cache_observes_muting_weight_key_edits_and_undo(self):
        import numpy as np
        from mocap.retarget.prop_steady import stabilise

        anchors = dict(self.anchors,frames=30,order=[0],parents=[-1])
        profile = dict(self.profile,prop=self.prop)
        layer = profile['layers'][0]
        layer['keys']['Root'] = [[9,0.,0.,0.],[10,.5,0.,0.],[11,0.,0.,0.]]
        source = np.tile(np.eye(4),(30,2,1,1))

        def probe(m,*args,**kwargs):
            return np.eye(3),m[0,:3,3].copy()

        def result(i=10):
            return stabilise(anchors,profile,i,30.,np.eye(3),np.zeros(3))[1][0]

        with patch('mocap.retarget.contact_lock.frames_for',return_value=source), \
                patch('mocap.retarget.prop_motion.constrain',side_effect=probe) as calc:
            first = result()
            self.assertLess(first,0.)
            count = calc.call_count
            self.assertEqual(result(),first)
            self.assertEqual(calc.call_count,count)
            layer['mute'] = True
            self.assertEqual(result(),0.)
            layer['mute'] = False
            layer['weight'] = .5
            self.assertAlmostEqual(result(),first*.5)
            layer['keys']['Root'][1][1] *= -1.
            self.assertAlmostEqual(result(),-first*.5)
            result(12)
            layer['keys']['Root'][1][1] = .5
            layer['weight'] = 1.
            self.assertEqual(result(),first)
            profile['layers'] = []
            self.assertEqual(result(),0.)

    @patch('mocap.prop_auto.analyse')
    @patch('mocap.prop_candidates.candidates')
    def test_confirmed_automatic_axis_preserves_existing_pulse(self,screen,detect):
        screen.return_value = self.rows
        detect.return_value = self.prop,'SAM 3.1'
        old = deepcopy(self.profile)
        profile,info = self.run_auto()
        self.assertTrue(info['applied'])
        self.assertEqual(self.profile,old)
        self.assertEqual(profile,dict(old,prop=self.prop))
        self.assertTrue(screen.call_args.kwargs['quick'])
        self.assertEqual(detect.call_args.args[:3],(self.path,30,30.))

    @patch('mocap.prop_auto.analyse')
    @patch('mocap.prop_candidates.candidates')
    def test_weak_brief_or_conflicting_hits_never_start_sam(self,screen,detect):
        for rows in [[],self.rows[:2],[(f,k,.81,x) for f,k,s,x in self.rows],
                     [(0,k,s,x) for f,k,s,x in self.rows],
                     self.rows+[(27,'pistol',.95,[.1,.2,.3,.2])]]:
            screen.return_value = rows
            self.assertIs(self.run_auto()[0],self.profile)
        detect.assert_not_called()

    @patch('mocap.prop_candidates.candidates')
    def test_rod_legacy_take_existing_edits_or_prop_are_never_reanalysed(self,screen):
        for take in [dict(rod={'id':1}),dict(layers={}),dict(prior_take=True)]:
            self.assertIs(self.run_auto(take)[0],self.profile)
        self.profile['prop'] = self.prop
        self.assertIs(self.run_auto()[0],self.profile)
        del self.profile['prop']
        self.profile['layers'][0]['name'] = 'Hand edits'
        self.assertIs(self.run_auto()[0],self.profile)
        screen.assert_not_called()

    def test_missing_legacy_profile_marks_only_the_same_actor_and_take(self):
        actor = dict(id='one',animation='a',takes=[dict(folder='take-0',start=0.,source=str(self.path))])
        owner = SimpleNamespace(characters=[actor],character_path=lambda s:self.path/s)
        original = dict(project=str(self.path),start=0.)
        takes = [original,dict(original,start=10.)]
        preserved = layer_profile.keep_layers(owner,'one',takes)
        self.assertTrue(preserved[0]['prior_take'])
        self.assertNotIn('prior_take',original)
        self.assertEqual(preserved[1],takes[1])
        self.assertEqual(layer_profile.keep_layers(owner,'two',takes),takes)

    @patch('mocap.prop_auto.analyse')
    @patch('mocap.prop_candidates.candidates')
    def test_wrong_actor_direction_kind_untracked_or_cv_only_rejected(self,screen,detect):
        screen.return_value = self.rows
        for axis in [[.25,.1,.75,.1],[.75,.5,.25,.5],[.25,.5,.25,.9],None]:
            p = deepcopy(self.prop)
            for s in p['track']['samples']:
                if axis is None:
                    s[4] = 0.
                else:
                    s[:4] = axis
            detect.return_value = p,'SAM 3.1'
            self.assertIs(self.run_auto()[0],self.profile)
        for p,method in [(self.prop,'OpenCV'),(None,'SAM 3.1'),(dict(self.prop,kind='rifle'),'SAM 3.1')]:
            detect.return_value = p,method
            self.assertIs(self.run_auto()[0],self.profile)

    @patch('mocap.prop_auto.analyse')
    @patch('mocap.prop_candidates.candidates')
    def test_unavailable_timeout_and_cancel_are_distinct(self,screen,detect):
        screen.return_value = self.rows
        detect.side_effect = RuntimeError('No device')
        self.assertEqual(self.run_auto()[1]['reason'],'unavailable')
        detect.side_effect = lambda p,n,f,progress:progress('shape',0,0)
        self.assertEqual(self.run_auto()[1]['reason'],'unconfirmed')
        detect.side_effect = lambda p,n,f,progress:progress('detect',1,15)
        with patch('mocap.prop_retarget.time.monotonic',side_effect=[0.,.1,100.,101.]):
            self.assertEqual(self.run_auto()[1]['reason'],'timeout')
        flags = iter([False,True])
        with self.assertRaises(InterruptedError):
            self.run_auto(cancel=lambda:next(flags))
        self.assertNotIn('prop',self.profile)
