import unittest

from mocap.retarget.easy import suggest, validate, NAMES, PARENTS, ROLES
from mocap.ue5_reference import load_profiles
from mocap.gemx_retarget import finger_mapping


class EasyTest(unittest.TestCase):
    def test_mixamo(self):
        names = ['sam:mixamorig:'+r for r in NAMES]
        parents = {n:names[PARENTS[i]] if i else None for i,n in enumerate(names)}
        self.assertEqual(validate(parents,suggest(parents)),names)
        self.assertNotIn('Head',suggest([*names,'other:Head']))
        with self.assertRaises(ValueError):
            validate(parents,dict(suggest(parents),LeftHand=names[-1]))

    def test_mannequins(self):
        for rig in load_profiles().values():
            parents = {n:rig.names[p] if p>=0 else None for n,p in zip(rig.names,rig.parents)}
            chosen = suggest(parents)
            self.assertEqual(set(chosen),set(ROLES))
            self.assertEqual(validate(parents,chosen)[9],'spine_05')

    def test_ue4_manual(self):
        names = 'pelvis thigh_l thigh_r spine_01 calf_l calf_r spine_02 foot_l foot_r spine_03 ball_l ball_r neck_01 clavicle_l clavicle_r head upperarm_l upperarm_r lowerarm_l lowerarm_r hand_l myWrist'.split()
        parents = {n:names[PARENTS[i]] if i else None for i,n in enumerate(names)}
        chosen = suggest(parents)
        with self.assertRaises(ValueError):
            validate(parents,chosen)
        chosen['RightHand']='myWrist'
        self.assertEqual(validate(parents,chosen),names)
        parents['myWrist']='lowerarm_l'
        with self.assertRaises(ValueError):
            validate(parents,chosen)

    def test_short_thumb_and_custom_spine(self):
        names = ('Pelvis Hip_L Hip_R Spine Knee_L Knee_R Spine2 Foot_L Foot_R Chest '
                 'Toe_L Toe_R Neck Shoulder_L Shoulder_R Head Arm_L Arm_R Elbow_L Elbow_R Hand_L Hand_R').split()
        parents = {n: names[PARENTS[i]] if i else None for i, n in enumerate(names)}
        parents.update(Spine3='Spine2', Chest='Spine3', Knee_corrector_L='Knee_L')
        for side in ('L', 'R'):
            for digit in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
                parent = 'Hand_' + side
                for i in range(1, 3 if digit == 'Thumb' else 4):
                    name = f'{digit}{i}_{side}'
                    parents[name] = parent
                    parent = name
                parents[f'{digit}_End_{side}'] = parent
        chosen = suggest(parents)
        self.assertEqual(validate(parents, chosen), names)
        self.assertEqual(len(chosen), 50)
        self.assertNotIn('LeftHandThumb3', chosen)
        self.assertEqual(chosen['RightHandThumb2'], 'Thumb2_R')

    def test_numbering_and_ambiguous_fingers(self):
        names = ['L_Index_00', 'L_Index_01', 'L_Index_02', 'L_Index_02_Twist',
                 'L_Little_01', 'R_Hand_Middle_03', 'DEF-f_ring.02.R']
        chosen = suggest(names)
        self.assertEqual([chosen[f'LeftHandIndex{i}'] for i in (1, 2, 3)], names[:3])
        self.assertEqual(chosen['LeftHandPinky1'], 'L_Little_01')
        self.assertEqual(chosen['RightHandMiddle3'], 'R_Hand_Middle_03')
        self.assertEqual(chosen['RightHandRing2'], 'DEF-f_ring.02.R')
        self.assertEqual(suggest(names + ['L_Index_03'])['LeftHandIndex1'], 'L_Index_01')
        self.assertNotIn('LeftHandIndex1', suggest(['Index1_L', 'LeftHandIndex1']))
        self.assertNotIn('RightHandThumb3', suggest(['Thumb_03_End_R', 'Thumb_03_Twist_R']))

    def test_native_finger(self):
        fingers = {'LeftHandIndex1':'index_01_l'}
        self.assertEqual(finger_mapping('mixamo',['index_01_l','RightHandIndex1'],{'easy_fingers':fingers}),
                         {'index_01_l':'LeftHandIndex2'})


class PresetTest(unittest.TestCase):
    def test_select_preset(self):
        from unittest.mock import Mock, patch
        from mocap import mannequins
        source = dict(name='Actor', takes=[{}])
        w = Mock(busy=False, contact_saving=False, characters=[])
        w.character_sources.return_value = [source]
        w.character_path.side_effect = lambda path:path
        with patch.object(mannequins, 'LIBRARY') as library:
            library.__truediv__.return_value.is_file.return_value = True
            for key in ('manny','quinn','ue4','mixamo'):
                mannequins.apply(w,key)
                job = w.start_character_job.call_args.args[0]
                self.assertEqual((job['mode'],job['preset'],job['easy_source']),('import',key,source))
                library.__truediv__.assert_called_with(key+'.fbx')

    def test_reuse_preset(self):
        from unittest.mock import Mock, patch
        from mocap import mannequins
        c = dict(id='abc',preset='ue4')
        w = Mock(busy=False, contact_saving=False, characters=[c])
        source = dict(name='Actor', takes=[{}])
        w.character_sources.return_value = [source]
        with patch.object(mannequins,'focus') as focus:
            mannequins.apply(w,'ue4')
            focus.assert_called_once_with(w,c)
        w.retarget_character.assert_called_once_with(c,source)
        w.start_character_job.assert_not_called()
