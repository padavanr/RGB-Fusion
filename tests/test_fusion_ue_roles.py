"""Import-only Unreal role detection; never change solver-time role discovery."""
import unittest
from mocap.retarget.easy import FINGERS, suggest, validate
from mocap.retarget.fbx_roles import direct_fbx_mapping, suggest_fbx
from mocap.retarget.mapping import NAMES, PARENTS, body_mapping


def mannequin(spines=3, qualify=lambda x:x):
    p = {'root': None, 'pelvis':'root'}
    parent = 'pelvis'
    for i in range(spines):
        n = f'spine_{i+1:02}'
        p[n], parent = parent, n
    chest = parent
    p.update(neck_01=chest, neck_02='neck_01', head='neck_02')
    for lr in ('l','r'):
        for start, names in ((chest, ('clavicle','upperarm','lowerarm','hand')),
                             ('pelvis', ('thigh','calf','foot','ball'))):
            prev = start
            for name in names:
                n = name + '_' + lr
                p[n], prev = prev, n
        for digit in ('thumb','index','middle','ring','pinky'):
            prev = 'hand_' + lr
            if digit != 'thumb':
                n = digit + '_metacarpal_' + lr
                p[n], prev = prev, n
            for n in range(1,4):
                key = f'{digit}_{n:02}_{lr}'
                p[key], prev = prev, key
    return {qualify(k):qualify(v) if v else None for k,v in p.items()}


class UnrealFbxRoles(unittest.TestCase):
    def test_auto_and_explicit_profiles_match_verified_standard_presets(self):
        for count,profile in ((3,'ue4'),(5,'ue5')):
            parents = mannequin(count)
            expected = suggest(parents, profile)
            for choice in ('auto',profile):
                self.assertEqual(expected, suggest_fbx(parents, choice))
            sem = {}
            self.assertEqual(direct_fbx_mapping(parents,sem), validate(parents,expected))
            self.assertEqual(sem['easy_fingers'],{k: expected[k] for k in FINGERS})

    def test_case_namespace_and_hierarchy(self):
        q = lambda n: 'Crowd:actorA:' + n.upper()
        p = mannequin(4,q)
        # A numbered branch disconnected from the real torso is not a vertebra.
        p[q('spine_05')] = q('hand_l')
        p[q('spine_02_corrective')] = q('spine_02')
        p[q('ik_hand_l')] = q('root')
        sem = {}
        mapped = direct_fbx_mapping(p, sem)
        self.assertEqual([mapped[i] for i in (3,6,9)],list(map(q,('spine_01','spine_02','spine_04'))))
        self.assertEqual(mapped[20],q('hand_l'))
        self.assertEqual(sem['easy_fingers']['LeftHandIndex1'], q('index_01_l'))
        self.assertNotIn(q('index_metacarpal_l'),sem['easy_fingers'].values())

    def test_unrelated_branch_and_nonconsecutive_spine_numbers(self):
        q = lambda n: {'spine_01':'spine_03','spine_02':'spine_07', 'spine_03':'spine_09'}.get(n,n)
        p = mannequin(3,q)
        p['spine_05']='root'
        self.assertEqual(direct_fbx_mapping(p,{})[9], 'spine_09')
        p['clavicle_l']='spine_07'
        with self.assertRaisesRegex(ValueError,'three distinct spine'):
            direct_fbx_mapping(p,{})

    def test_body_ambiguity_fails_without_modifying_semantics(self):
        p = mannequin(); p['other:HAND_L']='lowerarm_l'; sem={}
        with self.assertRaisesRegex(ValueError,'LeftHand'):
            direct_fbx_mapping(p, sem)
        self.assertEqual(sem,{})
        p = mannequin(2)
        with self.assertRaisesRegex(ValueError,'three distinct spine'):
            direct_fbx_mapping(p, {})
        p = mannequin(); p['other:pelvis']='root'
        with self.assertRaises(ValueError):
            direct_fbx_mapping(p,{})

    def test_no_op_on_legacy_import_and_unsupported(self):
        names=['avatar:mixamorig:'+n for n in NAMES]
        parents={n:names[PARENTS[i]] if i else None for i,n in enumerate(names)}
        sem={'existing':'keep'}
        self.assertEqual(direct_fbx_mapping(parents,sem),body_mapping('mixamo',parents,sem))
        self.assertEqual(sem,{'existing':'keep'})
        self.assertEqual(suggest_fbx(parents,'auto'),suggest(parents,'auto'))
        with self.assertRaisesRegex(ValueError,'Missing or ambiguous'):
            direct_fbx_mapping({'unknown':None},{})

    def test_optional_digits_absent_or_ambiguous(self):
        p = mannequin(); del p['index_03_l']; p['index_00_l']='hand_l'
        p['duplicate:thumb_01_r']='hand_r'
        p['thumb_tip_l']='thumb_03_l'; p['index_twist_l']='hand_l'
        sem={}; direct_fbx_mapping(p,sem); values=sem['easy_fingers']
        self.assertEqual(values['LeftHandIndex1'],'index_01_l')
        self.assertEqual(values['LeftHandIndex2'],'index_02_l')
        self.assertNotIn('LeftHandIndex3', values)
        self.assertNotIn('index_00_l',values.values())
        self.assertFalse(any(k.startswith('RightHandThumb') for k in values))
        p = {n:v for n,v in mannequin().items() if not n.startswith(('thumb','index','middle','ring','pinky'))}
        p['LeftThumbMetacarpal']='hand_l'
        sem={}; self.assertEqual(len(direct_fbx_mapping(p,sem)),22); self.assertEqual(sem['easy_fingers'],{})
