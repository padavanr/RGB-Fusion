"""Synthetic archery sequences and unlabelled, static coloured meshes."""
import unittest
from unittest.mock import patch

import numpy as np

from mocap.retarget import bow, bow_video, prop_custom, prop_motion


def _mesh(*,string=True,limbs=True,segments=1):
    points,faces = [],[]
    def strip(rows):
        for j,(y,z,r) in enumerate(rows):
            base = len(points)
            for i in range(8):
                t = np.pi*i/4.
                points.append([r*np.cos(t),y,z+r*np.sin(t)])
                if j:
                    a,b = base+i,base+(i+1)%8
                    faces.extend([[a-8,b-8,b],[a-8,b,a]])
    if limbs:
        upper = [(.08,0.,.019),(.18,-.014,.016),(.34,-.037,.013),
                 (.58,-.095,.012),(.745,-.193,.009),(.8,-.196,.006)]
        strip([(-y,z,r) for y,z,r in upper[::-1]]+upper)
    if string:
        strip([(y,-.20,.001) for y in np.linspace(-.77,.77,segments+1)])
    v = np.array(points)
    return v,np.array(faces,np.uint32),np.full(v.shape,.65)


def _prop():
    custom = prop_custom.pack(*_mesh())
    return dict(custom=custom,**prop_custom.suggest(custom),surface_fit=True,keys=[[0,'left']],
                motion='follow',angles=[0.]*3,offset_cm=[0.]*3,stance=False)


def _legacy_prop():
    prop = _prop()
    prop.pop('rigid_bow')
    prop['bow'] = {}
    return prop


def _rig(n=50):
    names = ('LeftHand','RightHand','Neck','RightHandIndex3','RightHandMiddle3')
    anchors = dict(names=names,roles={r:i for i,r in enumerate(names)},
                   bind=np.tile(np.eye(4),(5,1,1)),frames=n)
    pose = np.tile(np.eye(4),(n,6,1,1))
    pose[:,0,2,3] = .62
    pose[:,1,2,3] = .02
    pose[:,3:5,1,3] = .035
    pose[:,3:5,2,3] = .02
    pose[:,3,0,3],pose[:,4,0,3] = -.007,.007
    return anchors,pose


class BowTests(unittest.TestCase):
    def test_subdivided_string_and_line_indices_even_with_shuffled_faces(self):
        for segments in [1,2,23,70]:
            v,f,c = _mesh(segments=segments)
            np.random.default_rng(42).shuffle(f)
            custom = prop_custom.pack(v,f,c)
            info = prop_custom.suggest(custom)
            self.assertTrue(info['rigid_bow'])
            self.assertNotIn('bow',info)
            prop = dict(info,custom=custom)
            verts,_,_,weights = bow.skin(prop)
            ids = bow.string_indices(prop)
            self.assertEqual(ids.dtype,np.uint32)
            np.testing.assert_array_equal(np.argmax(weights[ids],axis=1),[1,3,2])
            np.testing.assert_allclose(verts[ids,1],[.77,.03696,-.77],atol=.001)
            self.assertTrue(np.all(verts[ids,2]<-.18))

    def test_disconnected_or_bent_segments_do_not_count_as_a_string(self):
        v,f,c = _mesh(segments=32)
        v[-17*8:-16*8,2] += .029
        self.assertIsNone(bow.detect(v,f))
        v,f,c = _mesh(segments=32)
        f = f[(np.max(v[f,1],axis=1)<-.01)|(np.min(v[f,1],axis=1)>.01)|
              (np.max(v[f,2],axis=1)>-.175)]
        self.assertIsNone(bow.detect(v,f))

    def test_detects_cord_and_both_limbs_in_arbitrary_yaw_and_units(self):
        v,f,c = _mesh()
        for units in (1.,100.):
            r = prop_motion._rotation([0.,67.,0.])
            custom = prop_custom.pack((v@r.T+[.5,.4,.7])*units,f,c)
            suggestion = prop_custom.suggest(custom)
            self.assertEqual(suggestion['kind'],'staff')
            self.assertTrue(suggestion['rigid_bow'])
            self.assertNotIn('bow',suggestion)
            self.assertAlmostEqual(suggestion['length_cm'],160.,places=3)
            verts = prop_custom.aligned(dict(suggestion,custom=custom))[0]
            self.assertLess(float(verts[-1,2]),-.16)
            self.assertLess(abs(float(verts[-1,0])),.003)

    def test_rejects_lone_wire_unstrung_mesh_and_parallel_staff(self):
        for v,f,c in (_mesh(string=False),_mesh(limbs=False)):
            self.assertIsNone(bow.detect(v,f))
        v,f,c = _mesh()
        v[:-16,2] = 0.
        self.assertIsNone(bow.detect(v,f))
        for kind in ('staff','sword','rifle','pistol'):
            from mocap.retarget.prop_mesh import geometry
            spacing,length = (0.,22.) if kind=='pistol' else (24.,102.)
            v,f,c = geometry(dict(kind=kind,diameter_mm=32.,spacing_cm=spacing,length_cm=length))
            self.assertIsNone(bow.detect(v,f))

    def test_skin_splits_long_edges_and_preserves_colour_and_winding(self):
        prop = _prop()
        v,f,c,w = bow.skin(prop)
        self.assertGreater(len(v),prop['custom']['vertices'])
        np.testing.assert_allclose(w.sum(1),1.,atol=1.e-6)
        np.testing.assert_allclose(c,.65,atol=1.e-6)
        self.assertTrue(np.all(w>=0.))
        self.assertTrue(np.any(w[:,3]>.999))
        self.assertTrue(np.all(w[np.abs(v[:,2])<.01,0]>.999))
        nock_height = float(v[np.argmax(w[:,3]),1])
        y = v[f,1]-nock_height
        self.assertFalse(np.any((v[f,2].max(1)<-.195)&(y.min(1)<-.001)&(y.max(1)>.001)))
        normals = np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
        self.assertTrue(np.all(np.linalg.norm(normals,axis=1)>1.e-10))

    def test_draw_follows_two_fingers_and_returns_without_integrating(self):
        a,pose = _rig()
        prop = _legacy_prop()
        prop['bow'] = dict(hand='left',fps=30.,pulls=[[0,22]])
        prop_motion.validate(prop,len(pose))
        m = np.eye(4)
        m[2,3] = .62
        start = bow.palette(pose[6],6,a,prop,m)
        end = bow.palette(pose[49],49,a,prop,m)
        partial = bow.palette(pose[23],23,a,prop,m)
        np.testing.assert_allclose(end,np.repeat(m[None],4,axis=0))
        np.testing.assert_allclose(start,bow.palette(pose[6],6,a,prop,m))
        self.assertLess(start[3,2,3],partial[3,2,3])
        self.assertLess(partial[3,2,3],m[2,3])
        self.assertLess(start[1,2,3],m[2,3])
        self.assertGreater(start[2,1,3],0.)
        v,_,_,w = bow.skin(prop)
        nock = v[w[:,3]>.999].mean(0)
        np.testing.assert_allclose(nock+start[3,:3,3],[0.,.035,.02],atol=.001)
        for j in (1,2):
            tip = v[w[:,j]>.999].mean(0)
            original = np.linalg.norm(tip-nock)
            drawn = np.linalg.norm(tip+start[j,:3,3]-nock-start[3,:3,3])
            self.assertAlmostEqual(original,drawn,delta=.003)

    def test_placement_is_applied_once_including_twist_and_scale(self):
        a,pose = _rig()
        prop = _legacy_prop()
        prop['bow'] = dict(hand='left',fps=30.,pulls=[[0,22]])
        prop['placement'] = dict(scale=1.1,angles=[0.,32.,0.],offset_cm=[.5,2.,4.])
        m = np.eye(4)
        m[:3,:3] = prop_motion._rotation([0.,-32.,0.])
        m[:3,3] = [0.,0.,.62]
        v,_,_,w = bow.skin(prop)
        nock = v[w[:,3]>.999].mean(0)
        mat = bow.palette(pose[0],0,a,prop,m)[3]
        np.testing.assert_allclose(mat[:3,:3]@nock+mat[:3,3],[0.,.035,.02],atol=.001)

    def test_invalid_profiles_cannot_override_a_nonbow_or_add_two_active_hands(self):
        prop = _legacy_prop()
        data = dict(hand='left',fps=30.,pulls=[[0,22]])
        for bad in (dict(hand='third'),dict(fps=float('nan')),dict(pulls=[[1,50]]),
                    dict(pulls=[[0,12],[12,16]]),dict(pulls=[[0,True]])):
            with self.assertRaises(ValueError):
                prop_motion.validate(dict(prop,bow=dict(data,**bad)),50)
        for bad in (dict(kind='sword'),dict(keys=[[0,'both_left']]),dict(drop_frame=2),
                    dict(custom=prop_custom.pack(*_mesh(string=False)))):
            with self.assertRaises(ValueError):
                prop_motion.validate(dict(prop,**bad),50)

    def test_analysis_uses_extension_and_obeys_explicit_side(self):
        anchors,frames = _rig()
        copy = frames.copy()
        sockets = {k:(np.eye(4),{}) for k in ('LeftHand','RightHand')}
        with patch('mocap.retarget.contact_lock.frames_for',return_value=frames), \
             patch('mocap.retarget.prop_motion._basic_hands',return_value=sockets):
            self.assertEqual(bow.analyze(anchors,_legacy_prop(),30.),
                             dict(hand='left',fps=30.,pulls=[[0,49]]))
            self.assertEqual(bow.analyze(anchors,_legacy_prop(),30.,hand='right')['hand'],'right')
        np.testing.assert_array_equal(frames,copy)

    def test_release_requires_a_sustained_line_and_allows_redraw(self):
        score = np.r_[np.ones(20),0.,np.ones(15),np.zeros(13),np.ones(15),np.zeros(10)]
        events = bow_video._disappearances(score,24.)
        self.assertEqual(events,[36,64])
        neck = np.zeros((len(score),3))
        palm = neck+[0.,0.,.64]
        hook = neck.copy()
        self.assertEqual(bow._intervals(palm,hook,neck,24.,events),[[0,35]])
        hook[42:49,2] = .33
        self.assertEqual(bow._intervals(palm,hook,neck,24.,events),[[0,35],[42,63]])
        hook[:,1] = -.65
        self.assertEqual(bow._intervals(palm,hook,neck,24.,events),[])

    def test_occasional_edges_do_not_replace_a_visible_shaft(self):
        import cv2
        image = np.full((220,330,3),130,np.uint8)
        pair = np.array([[295.,116.],[35.,108.]])
        cv2.rectangle(image,(114,60),(123,155),(20,20,20),-1)
        self.assertEqual(bow_video._shaft(image,pair,cv2),0.)
        cv2.line(image,(40,90),(289,98),(249,248,255),3)
        self.assertGreater(bow_video._shaft(image,pair,cv2),.7)


class RigidBowTests(unittest.TestCase):
    def setUp(self):
        names = ('LeftHand','RightHand','Neck','LeftArm','LeftForeArm','RightArm','RightForeArm')
        self.anchors = dict(names=names,roles={r:i for i,r in enumerate(names)},
                            bind=np.tile(np.eye(4),(len(names),1,1)),frames=60,folder='test')
        self.frames = np.tile(np.eye(4),(60,len(names)+1,1,1))
        self.frames[:,0,2,3] = .62
        self.frames[:,4,2,3] = .30
        self.sockets = {h:(np.eye(4),{}) for h in prop_motion.HANDS}
        self.prop = _prop()
        for path,value in [('contact_lock.frames_for',self.frames),('prop_motion._basic_hands',self.sockets)]:
            p = patch('mocap.retarget.'+path,return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def aim(self,i,*,hand=None,angles=None):
        sockets = [self.frames[i,j]@self.sockets[h][0] for j,h in enumerate(prop_motion.HANDS)]
        if hand is not None:
            sockets[0] = hand
        return bow.rigid_aim(self.frames[i],i,self.anchors,self.prop,sockets,None,0,
                             prop_motion._rotation(angles or [0.,0.,0.]),30.)

    def test_import_uses_body_only_and_ignores_old_tracking(self):
        from types import SimpleNamespace
        from mocap import prop_ui
        editor = SimpleNamespace(anchors=self.anchors,n=len(self.frames),fps=30.)
        for side in ('left','right'):
            with patch.object(bow,'analyze',side_effect=AssertionError), \
                    patch.object(bow_video,'releases',side_effect=AssertionError):
                p = prop_ui.imported(editor,self.prop['custom'],dict(track={'old':True}))
            self.assertEqual(p['keys'],[[0,side]])
            self.assertTrue(p['rigid_bow'])
            self.assertEqual(p['motion'],'follow')
            self.assertFalse({'bow','track','reload'} & set(p))
            self.frames[:,[0,1]] = self.frames[:,[1,0]]

    def test_rigid_grip_follows_wrist_tilt_with_fixed_arm_and_free_other_hand(self):
        self.frames[45:,0,:3,:3] = prop_motion._rotation([32.,0.,0.])
        self.frames[:,1,0,3] = np.linspace(-.4,.4,len(self.frames))
        copy = self.frames.copy()
        end,point = self.aim(59)
        first,_ = self.aim(0)
        np.testing.assert_allclose(end@first.T,prop_motion._rotation([32.,0.,0.]),atol=1.e-6)
        local = prop_motion.grip_contact(self.prop,0,0,base=True)[0]
        np.testing.assert_allclose(point+end@local[:3,3],[0.,0.,.62],atol=1.e-8)
        self.aim(42)
        np.testing.assert_array_equal(end,self.aim(59)[0])
        np.testing.assert_array_equal(copy,self.frames)

    def test_an_isolated_bad_palm_does_not_flip_the_riser_or_move_its_pivot(self):
        self.sockets['LeftHand'][0][2,3] = .08
        self.frames[15,0,:3,:3] = prop_motion._rotation([180.,0.,0.])
        clean,origin = self.aim(10)
        repaired,center = self.aim(15)
        np.testing.assert_allclose(repaired,clean,atol=1.e-6)
        np.testing.assert_allclose(center,origin,atol=1.e-6)
        self.prop['stabilize'] = False
        self.assertLess(float(self.aim(15)[0][:,1]@clean[:,1]),-.99)

    def test_manual_wrist_and_prop_edits_survive_the_capture_filter(self):
        first,_ = self.aim(10)
        edited = self.frames[10,0].copy()
        edited[:3,3] += [.02,.1,-.12]
        edited[:3,:3] = prop_motion._rotation([0.,15.,-20.])
        basis,center = self.aim(10,hand=edited,angles=[12.,0.,0.])
        np.testing.assert_allclose(basis,edited[:3,:3]@first@prop_motion._rotation([12.,0.,0.]),atol=1.e-8)
        local = prop_motion.grip_contact(self.prop,0,0,base=True)[0]
        np.testing.assert_allclose(center+basis@local[:3,3],edited[:3,3],atol=1.e-8)

    def test_vertical_arm_has_a_valid_grip_and_no_arbitrary_world_heading(self):
        self.frames[:,0,:3,3] = [0.,.62,0.]
        self.frames[:,4,:3,3] = [0.,.3,0.]
        basis,_ = self.aim(0)
        self.assertAlmostEqual(np.linalg.det(basis),1.)
        np.testing.assert_allclose(basis,bow.grasp_rotation(self.prop,0).T,atol=1.e-8)
        np.testing.assert_allclose(basis,bow.grasp_rotation(self.prop,1),atol=1.e-8)

    def test_new_and_legacy_settings_are_mutually_exclusive(self):
        prop_motion.validate(self.prop,len(self.frames))
        prop_motion.validate(_legacy_prop(),len(self.frames))
        for change in (dict(bow={}),dict(keys=[[0,'both_left']]),dict(motion='strike'),
                       dict(keys=[[0,'left'],[25,'right']]),dict(kind='sword')):
            with self.assertRaises(ValueError):
                prop_motion.validate(dict(self.prop,**change),len(self.frames))

    def test_preview_and_export_keep_one_transform_and_the_original_mesh(self):
        from mocap import prop_view
        from mocap.retarget import prop_export
        matrix = np.eye(4)
        matrix[:3,:3],matrix[:3,3] = self.aim(12)
        self.anchors['_prop_output'] = np.tile(matrix,(len(self.frames),1,1))
        with patch.object(prop_motion,'transform',return_value=matrix), \
                patch.object(bow,'skin',side_effect=AssertionError), \
                patch.object(bow,'palette',side_effect=AssertionError):
            placed = prop_view.place(None,12,(self.anchors,self.prop))
            tracks = prop_export.tracks(self.anchors,dict(prop=self.prop))
        self.assertEqual(len(placed),2)
        self.assertEqual(list(tracks),['RGB_Prop'])
        np.testing.assert_array_equal(placed[1],tracks['RGB_Prop'][12])
        asset = placed[0]
        self.assertEqual(len(asset['vertices']),self.prop['custom']['vertices'])
        self.assertEqual(len(asset['faces']),self.prop['custom']['triangles'])
        self.assertNotIn('strand',asset)
        np.testing.assert_array_equal(asset['weights'][:,0],0.)
        np.testing.assert_array_equal(asset['weights'][:,1],1.)

    def test_grasp_faces_down_the_forearm_on_either_side(self):
        for side in (0,1):
            toward = -1. if side==0 else 1.
            lever = np.array([toward*(24.+self.prop['diameter_mm']*.5),0.,85.])
            fitted = prop_motion._grasp(self.prop,side) @ lever
            self.assertAlmostEqual(fitted[0],0.)
            self.assertGreater(fitted[2],0.)
            self.assertEqual(prop_motion._slot(self.prop,side),0.)
