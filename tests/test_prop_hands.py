"""Fit an ordinary prop to the bind hand without a tracked Rod or take."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mocap.retarget import animation_layers as layers, prop_hands
from mocap.retarget.full_body_ik import _turn

if __package__:
    from . import test_fusion_fingers as fixtures
else:
    import test_fusion_fingers as fixtures


def _rig(params, folder=None):
    indices = params['indices']
    names = params['rig']['semantic']['easy_fingers']
    roles = {role: indices[name] for role,name in names.items()}
    roles.update(LeftHand=indices['left'], RightHand=indices['right'])
    bind = np.tile(np.eye(4), (len(indices),1,1))
    bind[:,:3,3] = params['rest']
    parents = [-1]*len(bind)
    for role, i in roles.items():
        # Distinct bone rolls, non-unit FBX scale and non-anatomical axes.
        bind[i,:3,:3] = .01*_turn(np.array([.3, .41*i, -.15*i]))
        if role[-1] in '123':
            parent = role.split('Hand')[0]+'Hand' if role[-1]=='1' else role[:-1]+str(int(role[-1])-1)
            parents[i] = roles[parent]
    return dict(roles=roles, bind=bind, folder=folder, parents=parents, order=layers._order(parents))


def _preview(params, folder):
    mesh = params['skin_objects'][0]
    ids = [params['indices'][g.name] for g in mesh.vertex_groups]
    rows, weights, vertices = [], [], []
    for v in mesh.data.vertices:
        rows.append((len(weights),len(v.groups)))
        weights.extend((ids[g.group],g.weight) for g in v.groups)
        vertices.append(v.co)
    np.savez(folder/'preview.npz', rows=rows, weights=weights, vertices=vertices,
             faces=np.asarray(mesh.data.loop_triangles))
    return np.column_stack((vertices,np.ones(len(vertices)))), np.asarray(weights), np.asarray(rows)


def _gaps(posed, preview, world, diameter):
    p, packed, rows = preview
    palette = posed[packed[:,0].astype(int),:3]
    weighted = np.einsum('vij,vj->vi',palette,p.repeat(rows[:,1],axis=0))*packed[:,1,None]
    xyz = np.add.reduceat(weighted,rows[:,0],axis=0)
    return np.linalg.norm(np.cross(xyz-world[:3,3],world[:3,1]),axis=1)-.0005*diameter


class PropHandsTests(unittest.TestCase):
    def test_bind_socket_points_to_thumb_and_knuckles_for_both_hands(self):
        anchors = _rig(fixtures.sample())
        before = anchors['bind'].copy()
        narrow = prop_hands.prepare(anchors, 12.)
        wide = prop_hands.prepare(anchors, 70.)
        self.assertEqual(set(narrow), {'LeftHand','RightHand'})
        for hand, (socket, turns) in narrow.items():
            np.testing.assert_allclose(socket[:3,:3].T @ socket[:3,:3], np.eye(3), atol=1.e-10)
            self.assertAlmostEqual(np.linalg.det(socket), 1.)
            thumb = before[anchors['roles'][hand+'Thumb1'],:3,3]
            self.assertGreater(socket[:3,1] @ thumb, 0.)
            np.testing.assert_allclose(socket[:3,2], [0.,1.,0.], atol=1.e-10)
            np.testing.assert_allclose(wide[hand][0][:3,3]-socket[:3,3], [0.,0.,-.029], atol=1.e-9)
            self.assertEqual(len(turns),15)
            self.assertTrue(all(name.startswith(hand) and name!=hand for name in turns))
            np.testing.assert_allclose(np.linalg.norm(list(turns.values()),axis=1), 1.)
            self.assertFalse(np.allclose(turns[hand+'Middle2'],wide[hand][1][hand+'Middle2']))
        np.testing.assert_array_equal(anchors['bind'], before)

    def test_skinned_fingers_follow_a_rotated_moving_socket(self):
        params, _, _ = fixtures.PadFitTest.skinned()
        with TemporaryDirectory() as temp:
            a = _rig(params, Path(temp))
            preview = _preview(params, a['folder'])
            skin = np.tile(np.eye(4), (len(a['bind'])+1,1,1))
            wrist = a['roles']['LeftHand']
            skin[:,:3,3] = [1.3,-.17,.54]
            for d in (12.,32.,55.,70.):
                socket, turns = prop_hands.prepare(a, d)['LeftHand']
                turns['LeftHand'] = layers._rotation(np.array([43.,-15.,103.]))
                posed = layers._pose(skin,0,a,turns)
                world = posed[wrist] @ socket
                gap = _gaps(posed, preview, world, d)
                self.assertGreater(gap.min(),0.)
                self.assertLess(gap.reshape(5,-1).min(axis=1).max(),.004)

    def test_support_hand_opens_before_moving_away_and_keeps_fitted_pose(self):
        params, _, _ = fixtures.PadFitTest.skinned()
        with TemporaryDirectory() as temp:
            a = _rig(params, Path(temp))
            preview = _preview(params, a['folder'])
            skin = np.tile(np.eye(4), (len(a['bind'])+1,1,1))
            for d in (12.,32.,55.,70.):
                grip = prop_hands.prepare(a, d)['LeftHand']
                closed = {k:v.copy() for k,v in grip[1].items()}
                # Sample the start of the retreat and the reverse approach.
                for t in (.01,.03,.055,.10,.19,.10,.055,.03,.01,0.):
                    target, amount = prop_hands.release(a,'LeftHand',grip,1.-t,d)
                    self.assertEqual(amount,1.)
                    world = grip[0].copy()
                    world[:3,3] -= world[:3,0]*t*.30
                    posed = layers._pose(skin,0,a,target)
                    self.assertGreater(_gaps(posed,preview,world,d).min(),0.)
                for k,v in closed.items():
                    np.testing.assert_array_equal(target[k],v)
                    np.testing.assert_array_equal(grip[1][k],v)
                self.assertEqual(prop_hands.release(a,'LeftHand',grip,0.,d),({},0.))

    def test_backswing_exits_both_palms_without_changing_roll_or_slide(self):
        anchors = _rig(fixtures.sample())
        rotation = _turn(np.array([.46,-.75,1.43]))
        for hand, (socket, _) in prop_hands.prepare(anchors,32.).items():
            bind = anchors['bind'][anchors['roles'][hand]]
            target = np.array([-.31,.58,.67])
            seated = rotation @ bind[:3,:3]
            free = _turn(np.array([.04,.08,-.06])) @ rotation
            normal, axis, forward = (rotation @ socket[:3,:3]).T
            if hand=='RightHand':
                normal = -normal
            displacement = (free-rotation) @ (socket[:3,3]-bind[:3,3])
            pos = target-displacement-.01*normal-.043*forward+.014*axis
            goal = pos,free @ bind[:3,:3],1.
            point, turn, strength = prop_hands.passage(anchors,hand,socket,target,seated,goal,.88)
            travel = point-target+displacement
            self.assertGreater(travel @ normal,.02)
            self.assertLess(abs(travel @ forward),.02)
            self.assertAlmostEqual(travel @ axis,.014)
            np.testing.assert_array_equal(turn,goal[1])
            self.assertEqual(strength,1.)
            for weight in (0.,1.):
                self.assertIs(prop_hands.passage(anchors,hand,socket,target,seated,goal,weight),goal)

    def test_incomplete_mapping_uses_available_fingers_and_body_only_socket(self):
        a = _rig(fixtures.sample())
        for key in list(a['roles']):
            if key.startswith(('RightHandThumb','LeftHandPinky','LeftHandMiddle')):
                del a['roles'][key]
        partial = prop_hands.prepare(a, 32.)
        self.assertEqual(len(partial['LeftHand'][1]),9)
        self.assertEqual(len(partial['RightHand'][1]),12)
        for socket, _ in partial.values():
            self.assertAlmostEqual(np.linalg.det(socket),1.)
        a['roles'] = {'LeftHand':0,'LeftForeArm':1}
        a['bind'][1,:3,3] = [-.25,0.,0.]
        body = prop_hands.prepare(a,32.)
        self.assertEqual(list(body),['LeftHand'])
        socket, turns = body['LeftHand']
        self.assertFalse(turns)
        self.assertAlmostEqual(np.linalg.det(socket),1.)
        self.assertGreater(socket[0,3],.05)
        np.testing.assert_allclose(socket[:3,2],[1.,0.,0.])

    def test_unavailable_preview_falls_back_to_geometry(self):
        with TemporaryDirectory() as temp:
            a = _rig(fixtures.sample(), Path(temp))
            expected = prop_hands.prepare(a,32.)
            (a['folder']/'preview.npz').write_bytes(b'incomplete')
            actual = prop_hands.prepare(a,32.)
            for hand, (socket, turns) in actual.items():
                np.testing.assert_array_equal(socket, expected[hand][0])
                for name,q in turns.items():
                    np.testing.assert_array_equal(q, expected[hand][1][name])
            for d in (0.,11.9,70.1,np.nan):
                with self.assertRaises(ValueError):
                    prop_hands.prepare(a,d)
