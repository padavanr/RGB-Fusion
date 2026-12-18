"""Static prop import boundaries. These tests do not require a Blender installation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from mocap import prop_import as mesh


class PropImportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/'work'
        self.folder.mkdir()
        self.source = self.root/'source.obj'
        self.source.write_bytes(b'v 0 0 0\nv 50 0 0\nv 0 75 0\nf 1 2 3\n')

    def test_maya_cm_and_only_local_diffuse_color(self):
        data = (b'# This file uses centimeters as units for non-parametric coordinates.\n'
                b'mtllib color.mtl\nusemtl Blue\ncall cmd\n' + self.source.read_bytes())
        self.source.write_bytes(data)
        (self.root/'color.mtl').write_bytes(b'newmtl Blue\nKd 0.1 0.2 1\nmap_Kd ../texture.jpg\n')
        path, scale = mesh._stage(self.source, self.folder, None)
        self.assertEqual(scale, .01)
        self.assertIn(b'mtllib mesh.mtl', path.read_bytes())
        self.assertNotIn(b'call', path.read_bytes())
        self.assertEqual((self.folder/'mesh.mtl').read_bytes(), b'newmtl Blue\nKd 0.1 0.2 1\n')
        self.assertEqual(self.source.read_bytes(), data)

    def test_external_references_and_non_models(self):
        self.source.write_bytes(b'mtllib ../private.mtl\n' + self.source.read_bytes())
        _, scale = mesh._stage(self.source, self.folder, None)
        self.assertEqual(scale, 1.)
        self.assertFalse((self.folder/'mesh.mtl').exists())
        for suffix in ('.blend', '.fbx'):
            path = self.root/('bad'+suffix)
            path.write_bytes(b'not an FBX')
            with self.assertRaises(ValueError):
                mesh._stage(path, self.folder, None)
        with patch.object(mesh, 'MAX_BYTES', 8), self.assertRaises(ValueError):
            mesh._stage(self.source, self.folder, None)

    def test_worker_is_offline_and_killed_on_cancel(self):
        exe = self.root/'runtime_character/blender.exe'
        exe.parent.mkdir()
        exe.touch()
        child = Mock(pid=1)
        child.poll.return_value = None
        cancel = Mock(side_effect=[False, False, True])
        with patch('mocap.paths.ROOT', self.root), patch('mocap.prop_import.subprocess.Popen', return_value=child) as run:
            with self.assertRaises(InterruptedError):
                mesh.read_mesh(self.source, cancel)
        command = run.call_args.args[0]
        for option in ('--background', '--factory-startup', '--disable-autoexec', '--offline-mode'):
            self.assertIn(option, command)
        self.assertNotIn(str(self.source), command)
        self.assertFalse(run.call_args.kwargs['cwd'].exists())
        child.kill.assert_called_once()
        child.wait.assert_called_once()

    def test_reject_invalid_geometry_or_colour(self):
        vertices = np.eye(3, dtype=np.float32)
        vertices.tofile(self.folder/'points')
        vertices.tofile(self.folder/'colors')
        np.array([0, 1, 2], dtype=np.uint32).tofile(self.folder/'triangles')
        v, f, c = mesh._result(self.folder)
        self.assertEqual((v.shape, f.shape, c.shape), ((3, 3), (1, 3), (3, 3)))
        np.array([0, 1, 3], dtype=np.uint32).tofile(self.folder/'triangles')
        with self.assertRaises(ValueError):
            mesh._result(self.folder)
        f.tofile(self.folder/'triangles')
        (vertices * 2).tofile(self.folder/'colors')
        with self.assertRaises(ValueError):
            mesh._result(self.folder)
