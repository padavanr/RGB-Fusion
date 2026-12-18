"""Layer and texture choices for the Character Creator preview, without Blender."""
from types import SimpleNamespace as Record
import unittest

from mocap.retarget.cc_eyes import preview_eyes


def image(name, *, data=False, size=(64, 64)):
    return Record(name=name, filepath='//textures/' + name,
                  colorspace_settings=Record(is_data=data), size=size)


def material(name, base=None, *other):
    maps = [Record(type='TEX_IMAGE', image=entry) for entry in (base, *other) if entry]
    links = [Record(from_node=maps[0], from_socket=Record(name='Color'))] if base else []
    color = [.8, .7, .6, 1.]
    socket = Record(default_value=color, links=links, is_linked=bool(links))
    bs = Record(type='BSDF_PRINCIPLED', inputs={'Base Color': socket})
    return Record(name=name, diffuse_color=color, use_nodes=True, node_tree=Record(nodes=[bs, *maps]))


def mesh(name, *materials, used=None):
    obj = Record(name=name, data=Record(name=name, materials=materials))
    return obj, range(len(materials)) if used is None else used


class CCEyeTests(unittest.TestCase):
    def test_helpers_hide_even_without_maps_and_leave_lashes_alone(self):
        layers = preview_eyes([
            mesh('CC_Base_TearLine.001', None, material('Std_Tearline_L')),
            mesh('CC_Base_EyeOcclusion', material('Std_Eye_Occlusion_R', image('white.png'))),
            mesh('CC_Base_Body', material('ns:Std_Eye_Occlusion_L.001'), material('Std_Eyelash')),
        ])
        self.assertEqual(len(layers), 4)
        self.assertNotIn(('CC_Base_Body', 1), layers)
        for color, texture in layers.values():
            self.assertEqual(color[3], 0.)
            self.assertIsNone(texture)

    def test_pair_by_side_keep_own_map_and_borrow_only_for_missing_eye(self):
        left = image('Std_Cornea_L_Diffuse.png', data=True)
        right = image('Iris.png')
        name = 'ns:CC_Base_Eye.001'
        layers = preview_eyes([mesh(name,
            material('Std_Cornea_R', image('unused.png')),
            material('Std_Eye_L.001', image('missing.png', size=(0, 0)), image('Eye_Normal.png')),
            material('ns:Std_Cornea_L.001', left),
            material('Std_Eye_R', right))])
        self.assertIs(layers[name, 1][1], left)
        self.assertIs(layers[name, 3][1], right)
        for slot in (0, 2):
            self.assertEqual(layers[name, slot][0][3], 0.)
            self.assertIsNone(layers[name, slot][1])

    def test_fallback_rejects_noncolor_maps(self):
        color = image('Iris_Base_Color.png')
        for label in ('Normal', 'Opacity', 'Roughness', 'AO', 'Specular', 'Alpha', 'Bump'):
            with self.subTest(label=label):
                bad = image('Std_Eye_L_' + label + '.png')
                layers = preview_eyes([mesh('CC_Base_Eye',
                    material('Std_Eye_L', bad, image('unknown.png'), color),
                    material('Std_Eye_R', image('map.png', data=True), bad))])
                self.assertIs(layers['CC_Base_Eye', 0][1], color)
                self.assertIsNone(layers['CC_Base_Eye', 1][1])

    def test_cornea_remains_without_a_drawn_same_side_eye(self):
        color = image('Std_Cornea_L_Diffuse.png', data=True)
        layers = preview_eyes([mesh('CC_Base_Eye',
            material('Std_Cornea_L', color), material('Std_Eye_R'), material('Std_Eye_L'),
            used=[0, 1])])
        self.assertIs(layers['CC_Base_Eye', 0][1], color)
        self.assertEqual(layers['CC_Base_Eye', 0][0][3], 1.)
        self.assertIsNone(layers['CC_Base_Eye', 1][1])

    def test_split_meshes_and_ambiguous_pairs(self):
        source = image('Iris_Diffuse.png')
        meshes = [mesh('CC_Base_L_Eye.001', material('Material')),
                  mesh('CC_Base_Cornea_L', material('Material.001', source))]
        layers = preview_eyes(meshes)
        self.assertIs(layers['CC_Base_L_Eye.001', 0][1], source)
        self.assertEqual(layers['CC_Base_Cornea_L', 0][0][3], 0.)
        layers = preview_eyes(meshes + [mesh('CC_Base_L_Eye.002', material('Material.002'))])
        self.assertIs(layers['CC_Base_Cornea_L', 0][1], source)
        self.assertIsNone(layers['CC_Base_L_Eye.001', 0][1])

    def test_unrelated_objects_and_materials(self):
        for name in ('SKM_Manny_Simple', 'Eye', 'MainCharacter_Eyeball_L1', 'Hat'):
            self.assertEqual(preview_eyes([mesh(name, material('Eye_L'), material('Cornea_L'),
                material('Tearline'), material('EyeOcclusion'), material('Std_Eyebrow'))]), {})


if __name__ == '__main__':
    unittest.main()
