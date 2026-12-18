"""Hand changes on a moving, rotating prop, without a video or GPU."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from mocap.prop_support import support_keys
from mocap.prop_autogrip import _palms


def capture(fps=30, lead='right', action='reload'):
    n = 3*fps
    size = [960,720]
    body = np.ones((n,12,3))
    for j in (0,1):
        body[:,j::2,:2] = [400.+j*60.,250.]+220.*np.array([[0.,y] for y in (0.,.3,.56,.51,.94,1.37)])
    body[:,2:4,2] = 0.
    # A near orthographic view with continuous camera translation and roll.
    theta = np.linspace(-1.,1.,n)+(np.pi if lead=='left' else 0.)
    axis = np.column_stack((np.cos(theta),np.sin(theta)))
    normal = axis[:,::-1]*[1,-1]
    rear = np.column_stack((np.linspace(430,550,n),np.linspace(260,340,n)))
    end = rear+220.*.85*axis
    samples = np.column_stack((rear/size,end/size,np.ones(n)))
    events = [[0,'both_'+lead]]
    prop = dict(kind='rifle',keys=events,motion='video',spacing_cm=30.,
                track=dict(size=size,samples=samples.tolist()))
    primary = int(lead=='right')
    secondary = 1-primary
    along = np.full(n,.30)
    side = np.zeros(n)
    if action=='reload':
        side[fps:fps+fps//2] = .34
        along[fps+fps//2:2*fps] = .05
        side[-fps//2:] = .42
    elif action=='flicker':
        side[fps:fps+2] = .35
    elif action=='slide':
        along[fps:2*fps] = .05
    elif action in ('both','lost','missing'):
        side[fps:2*fps] = .42
    if action=='missing':
        body[fps:2*fps,4+secondary,2] = 0.
    if action=='lost':
        for row in prop['track']['samples'][fps:2*fps]:
            row[4] = 0.
    body[:,4+primary,:2] = rear+220.*(.26*axis+.05*normal)
    body[:,4+secondary,:2] = body[:,4+primary,:2]+220.*(along[:,None]*axis+side[:,None]*normal)
    if action=='both':
        body[fps:2*fps,4+primary,:2] += 220.*.42*normal[fps:2*fps]
    return prop,body


class PropSupportTests(unittest.TestCase):
    def test_return_near_main_hand_is_not_a_new_fore_end_grasp(self):
        for fps in (24,30,60):
            for lead in ('left','right'):
                with self.subTest(fps=fps,lead=lead):
                    prop,body = capture(fps,lead)
                    clean = deepcopy(prop)
                    with patch('mocap.prop_support.landmarks',return_value=(body,None)):
                        keys = support_keys(Path(),prop,fps)
                    self.assertEqual(keys,[[0,'both_'+lead],[fps,lead],[2*fps,'both_'+lead],[5*fps//2,lead]])
                    self.assertEqual(prop,clean)

    def test_blips_sliding_whole_prop_and_lost_observations(self):
        for action in ('flicker','slide','both','lost','missing'):
            with self.subTest(action=action):
                prop,body = capture(action=action)
                with patch('mocap.prop_support.landmarks',return_value=(body,None)):
                    self.assertEqual(support_keys(Path(),prop,30),prop['keys'])

    def test_only_confirmed_motion_can_backdate_to_open_palm(self):
        prop,body = capture()
        obs = _palms(body,None,np.full(len(body),220.),prop['track']['size'])
        obs[2][8:13,0] = True
        obs[2][27:30,0] = True
        with patch('mocap.prop_support.landmarks',return_value=(body,None)), \
                patch('mocap.prop_support._palms',return_value=obs):
            self.assertEqual(support_keys(Path(),prop,30)[1],[27,'right'])
        # A long blind interval cannot establish that the hand just left.
        for row in prop['track']['samples'][12:30]:
            row[4] = 0.
        with patch('mocap.prop_support.landmarks',return_value=(body,None)):
            self.assertEqual(support_keys(Path(),prop,30)[1],[75,'right'])

    def test_manual_changes_and_other_prop_types_survive(self):
        prop,_ = capture()
        with patch('mocap.prop_support.landmarks') as read:
            for changes in (dict(keys=[[0,'right']]),dict(keys=[[0,'both_left'],[12,'left']]),
                            dict(kind='pistol'),dict(kind='sword'),dict(motion='follow')):
                edited = dict(prop,**changes)
                self.assertEqual(support_keys(Path(),edited,30),edited['keys'])
            read.assert_not_called()
        with patch('mocap.prop_support.landmarks',return_value=(None,None)):
            self.assertEqual(support_keys(Path(),prop,30),prop['keys'])
