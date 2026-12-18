"""Reopen the original baked hand outside the seated grip only."""
import unittest

import numpy as np

from mocap.retarget import contact_lock, grip_alignment, grip_opening
from mocap.retarget.full_body_ik import _turn


def _scene(side='LeftHand', flip=False):
    sign = 1 if side == 'LeftHand' else -1
    roles = {side: 0}
    bind = np.tile(np.eye(4), (16,1,1))
    bind[:,:3,:3] *= .01
    parents = [-1]
    for digit, x in zip(('Thumb','Index','Middle','Ring','Pinky'), [.05,.036,.012,-.012,-.036]):
        for i in range(1,4):
            j = len(roles)
            roles[side+digit+str(i)] = j
            parents.append(0 if i == 1 else j-1)
            bind[j,:3,3] = [sign*x,0.,.09+(i-1)*.025]
    anchors = dict(bind=bind, roles=roles, parents=parents)
    n = 48
    skin = np.tile(np.eye(4), (n,17,1,1))
    skin[:,5:7,:3,:3] = _turn(np.array([-1.,0.,0.]))
    shaft = np.tile([0.,.04,.09,1.,0.,0.,.65], (n,1))
    if flip:
        shaft[::2,3] *= -1.
    seated = (np.arange(n)>=12) & (np.arange(n)<36)
    points = np.zeros((n,3))
    basis = np.tile(np.eye(3), (n,1,1))
    lead = grip_alignment._approach(seated, 60., points, basis, shaft[:,6]>0., points, basis)
    anchors['_contacts'] = dict(surface=(shaft,.016,{side:None}),
                                clearance={side:(seated,lead)},
                                grip={side:(points,basis,seated.astype(float))})
    return anchors, skin


def _prepare(a, skin):
    cache = a['_contacts']
    cache['opening'] = grip_opening.prepare(a, skin, cache, 60.)
    return cache['opening']


class OpeningTests(unittest.TestCase):
    def test_palm_normal_and_thumb_opposition_at_both_boundaries(self):
        for side in ('LeftHand','RightHand'):
            a, skin = _scene(side, flip=True)
            opening = _prepare(a, skin)
            seated, lead = a['_contacts']['clearance'][side]
            self.assertFalse(any(seated[f] for f in opening))
            for f, target in [(11,12),(36,35)]:
                edge, offset, orientation, weight = lead[f]
                self.assertEqual((edge,weight), (target,1.))
                np.testing.assert_allclose(offset, [0.,-.48*.072,0.], atol=1.e-9)
                np.testing.assert_allclose(orientation.basis, np.eye(3), atol=1.e-9)
                _, deltas = opening[f][side]
                self.assertGreater(deltas[side+'Index2'][1], 0.)
                self.assertLess(deltas[side+'Thumb2'][1], 0.)
                np.testing.assert_allclose(np.linalg.norm(list(deltas.values()),axis=1), 1.)
            self.assertNotIn(0, opening)
            self.assertNotIn(len(skin)-1, opening)

    def test_discontinuous_rod_and_incomplete_hands_skip_the_new_path(self):
        for fault in ('missing', 'jump'):
            a, skin = _scene()
            if fault == 'missing':
                del a['roles']['LeftHandThumb2']
            else:
                a['_contacts']['surface'][0][[11,36],1] += 1.
            self.assertFalse(_prepare(a, skin))

    def test_manual_pin_or_free_and_disabled_grip_override_opening(self):
        a, skin = _scene()
        _prepare(a, skin)
        config = contact_lock.settings(60.)
        profile = dict(contacts=config)
        self.assertTrue(grip_opening.changes(11, a, profile))
        for mode,frame in [('pin',11), ('free',12)]:
            contact_lock.override(config,'LeftHand',frame,frame+1,mode,np.eye(4))
            self.assertFalse(grip_opening.changes(11, a, profile))
            contact_lock.override(config,'LeftHand',frame,frame+1,'auto')
        config['grip'] = False
        self.assertFalse(grip_opening.changes(11, a, profile))
