"""Static FBX / OBJ import in a disposable, offline Blender process."""

import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np


MAX_VERTICES = 60_000
MAX_FACES = 90_000
MAX_BYTES = 64 * 1024**2
TIMEOUT = 90.


def _cancel(cancel):
    if cancel is not None and (cancel() if callable(cancel) else cancel.is_set()):
        raise InterruptedError('Prop import cancelled.')


def _material(path, name, folder):
    """Only import literal diffuse colours from a sibling MTL. Never follow texture paths."""
    if not name or any(ch in name for ch in b'/\\:\x00') or not name.lower().endswith(b'.mtl'):
        return
    material = path.parent / os.fsdecode(name)
    if not material.is_file() or material.resolve().parent != path.parent or material.stat().st_size > 2**20:
        return
    with material.open('rb') as src, (folder/'mesh.mtl').open('wb') as dst:
        for line in src:
            parts = line.partition(b'#')[0].split()
            if parts and parts[0] == b'newmtl':
                dst.write(b' '.join(parts) + b'\n')
            elif len(parts) == 4 and parts[0] == b'Kd':
                try:
                    rgb = [float(x) for x in parts[1:]]
                except ValueError:
                    continue
                if all(0 <= v <= 1 for v in rgb):
                    dst.write(b' '.join(parts) + b'\n')


def _stage(path, folder, cancel):
    ext = path.suffix.lower()
    if ext not in ('.fbx', '.obj') or not path.is_file() or not 0 < path.stat().st_size <= MAX_BYTES:
        raise ValueError('Choose a non-empty FBX or OBJ up to 64 MiB.')
    target = folder / ('mesh' + ext)
    scale = 1.
    with path.open('rb') as src, target.open('xb') as dst:
        if ext == '.fbx':
            if not src.read(21).startswith(b'Kaydara FBX Binary  \0'):
                raise ValueError('Export a binary FBX or an OBJ from Maya.')
            src.seek(0)
            while block := src.read(1024**2):
                _cancel(cancel)
                if src.tell() > MAX_BYTES:
                    raise ValueError('FBX size limit exceeded.')
                dst.write(block)
        else:
            # Maya OBJ declares the scene unit in a comment. Without a declaration
            # OBJ coordinates are unitless and are taken as metres.
            mtl = None
            for i, line in enumerate(src):
                if not i % 1024:
                    _cancel(cancel)
                if len(line) > 1024**2 or src.tell() > MAX_BYTES:
                    raise ValueError('OBJ size limit exceeded.')
                if i < 32 and line.startswith(b'#'):
                    match = re.search(rb'this file uses (\w+) as units', line.lower())
                    if match:
                        unit = match[1].rstrip(b's')
                        scale = {b'centimeter': .01, b'cm': .01, b'millimeter': .001, b'mm': .001,
                                 b'inch': .0254, b'inche': .0254, b'foot': .3048, b'feet': .3048}.get(unit, 1.)
                fields = line.partition(b'#')[0].split(None, 1)
                if len(fields) != 2:
                    continue
                key, value = fields[0], fields[1].strip()
                if key == b'mtllib' and mtl is None:
                    mtl = value
                    dst.write(b'mtllib mesh.mtl\n')
                elif key in (b'o', b'g', b'v', b'vn', b'vt', b'f', b'usemtl', b's'):
                    dst.write(key + b' ' + value.replace(b'\r', b' ') + b'\n')
            _material(path, mtl, folder)
    return target, scale


def _colors(mesh, tris):
    # Blender stores material diffuse colours in linear RGB. In the preview
    # and shared prop format they are display-referred sRGB.
    palette = []
    for mat in mesh.materials:
        color = mat.diffuse_color if mat else (.4, .4, .4, 1.)
        if mat and mat.use_nodes:
            node = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if node:
                color = node.inputs['Base Color'].default_value
        palette.append(color[:3])
    rgb = np.clip(np.asarray(palette + [(.4, .4, .4)]), 0., 1.)
    rgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb**(1/2.4) - .055)
    indices = np.empty(len(tris), np.int32)
    tris.foreach_get('material_index', indices)
    return rgb[np.clip(indices, 0, len(palette))]


def _part(obj, mesh, scale):
    mesh.calc_loop_triangles()
    tris = mesh.loop_triangles
    faces = np.empty((len(tris), 3), np.int32)
    tris.foreach_get('vertices', faces.ravel())
    points = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get('co', points.ravel())
    matrix = np.asarray(obj.matrix_world)
    if np.linalg.det(matrix[:3, :3]) < 0:
        faces = faces[:, ::-1]
    points = points @ matrix[:3, :3].T + matrix[:3, 3]
    points = points[:, (0, 2, 1)] * [scale, scale, -scale]
    color = _colors(mesh, tris)
    # Split shared vertices only at material boundaries.
    palette, ids = np.unique(color, axis=0, return_inverse=True)
    codes = faces.astype(np.int64) * len(palette) + ids.reshape(-1, 1)
    keys, inverse = np.unique(codes, return_inverse=True)
    return points[keys // len(palette)], inverse.reshape(-1, 3), palette[keys % len(palette)]


def _convert(path, scale):
    import bpy
    from bpy_extras import image_utils
    from unittest.mock import patch

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if path.suffix == '.fbx':
        # use_image_search=False alone still allows absolute texture references.
        blank = bpy.data.images.new('Placeholder', width=1, height=1)
        with patch.object(image_utils, 'load_image', return_value=blank):
            bpy.ops.import_scene.fbx(filepath=str(path), use_anim=False, use_custom_props=False,
                                     use_image_search=False, use_custom_normals=False)
    else:
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis='NEGATIVE_Z', up_axis='Y',
                              use_split_objects=True, use_split_groups=False, validate_meshes=True)
    bpy.context.view_layer.update()
    objects = [o for o in bpy.context.scene.objects if o.type == 'MESH' and o.data.polygons]
    vertices = sum(len(o.data.vertices) for o in objects)
    faces = sum(len(o.data.loops) - 2*len(o.data.polygons) for o in objects)
    if not objects or len(objects) > 2048 or not 0 < faces <= 2_000_000 or vertices > 2_000_000:
        raise ValueError('Empty or excessively complex mesh.')
    ratio = min(MAX_VERTICES/vertices, MAX_FACES/faces)
    parts = []
    used = total = 0
    for obj in objects:
        mesh = obj.data
        if ratio < 1 and len(mesh.polygons) > 3:
            obj.modifiers.clear()
            mod = obj.modifiers.new('Reduce', 'DECIMATE')
            mod.ratio = .85 * ratio
            mod.use_collapse_triangulate = True
            mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        if not mesh.polygons:
            continue
        v, f, c = _part(obj, mesh, scale)
        parts.append((v, f+used, c))
        used += len(v)
        total += len(f)
        if used > MAX_VERTICES or total > MAX_FACES:
            raise ValueError('Simplify the mesh to 60,000 vertices and 90,000 triangles.')
    if not parts:
        raise ValueError('No triangles found.')
    for name, arrays, dtype in zip(('points', 'triangles', 'colors'), zip(*parts), (np.float32, np.uint32, np.float32)):
        np.concatenate(arrays).astype(dtype).tofile(path.parent/name)


def _result(folder):
    def array(name, dtype, limit):
        path = folder / name
        size = path.stat().st_size
        if not 0 < size <= limit*12 or size % 12:
            raise ValueError('Invalid converted mesh size.')
        return np.fromfile(path, dtype=dtype).reshape(-1, 3)

    v = array('points', np.float32, MAX_VERTICES)
    f = array('triangles', np.uint32, MAX_FACES)
    c = array('colors', np.float32, MAX_VERTICES)
    if (len(v) != len(c) or len(v) < 3 or f.max() >= len(v) or not np.isfinite(v).all()
            or not np.isfinite(c).all() or c.min() < 0 or c.max() > 1):
        raise ValueError('Invalid converted mesh data.')
    return v, f, c


def read_mesh(path, cancel=None):
    """Return world-space vertices in metres (+Y up), triangle indices and sRGB colours."""
    import psutil
    from .paths import ROOT
    _cancel(cancel)
    blender = ROOT/'runtime_character/blender.exe'
    if not blender.is_file() or blender.resolve() != blender:
        raise RuntimeError('The bundled Blender runtime is unavailable.')
    with TemporaryDirectory(prefix='rgb_mesh_') as temp:
        folder = Path(temp)
        source, scale = _stage(Path(path).resolve(), folder, cancel)
        command = [str(blender), '--background', '--factory-startup', '--disable-autoexec', '--offline-mode',
                   '--threads', '2', '--python-exit-code', '1', '--python', str(Path(__file__).resolve()),
                   '--', str(source), str(scale)]
        env = dict(os.environ, TEMP=temp, TMP=temp, TMPDIR=temp, PYTHONDONTWRITEBYTECODE='1',
                   BLENDER_USER_CONFIG=temp, BLENDER_USER_SCRIPTS=temp, BLENDER_USER_EXTENSIONS=temp)
        process = subprocess.Popen(command, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            deadline = time.monotonic() + TIMEOUT
            while process.poll() is None:
                _cancel(cancel)
                if time.monotonic() > deadline:
                    raise RuntimeError('Prop import timed out.')
                try:
                    if psutil.Process(process.pid).memory_info().rss > 3 * 1024**3:
                        raise RuntimeError('Prop import exceeded the memory limit.')
                except psutil.NoSuchProcess:
                    break
                time.sleep(.08)
            _cancel(cancel)
            if process.wait():
                error = folder/'error.txt'
                raise ValueError(error.read_text('utf8') if error.exists() else 'Cannot import this prop mesh.')
            return _result(folder)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()


if __name__ == '__main__':
    source = Path(sys.argv[-2])
    try:
        _convert(source, float(sys.argv[-1]))
    except Exception as exc:
        (source.parent/'error.txt').write_text(str(exc)[:400], encoding='utf8')
        raise
