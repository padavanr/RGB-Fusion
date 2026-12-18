"""Original-size base-color images and per-corner UVs, independent of motion."""
import hashlib
import json
import shutil
import uuid
from pathlib import Path

import numpy as np

from ..character_textures import CC_EYE_CACHE, cache_name
from .cc_eyes import preview_eyes
from .file_paths import io_path


def _opacity(bs, tex):
    """CC exports use a separate grayscale map for lashes, brows and hair."""
    alpha = bs.inputs.get('Alpha') if bs else None
    if not alpha or not alpha.is_linked:
        return None
    link = alpha.links[0]
    node = link.from_node
    if node.type != 'TEX_IMAGE' or link.from_socket.name != 'Color':
        return None
    mask = node.image
    if (not mask or mask == tex or min(mask.size) <= 0 or 'opacity' not in mask.name.casefold()
            or mask.size[0] * mask.size[1] * 4 > 256 * 1024**2):
        return None
    return mask


def _rgba(image):
    w, h = image.size
    pixels = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(pixels)
    np.clip(pixels, 0, 1, out=pixels)
    pixels *= 255
    return pixels.reshape(h, w, 4).astype(np.uint8)


def _resize_uv(pixels, w, h):
    """Sample texel centers in UV space without modifying the packed images."""
    if pixels.shape[:2] == (h, w):
        return pixels
    x = ((np.arange(w) + .5) * pixels.shape[1] / w).astype(np.intp)
    y = ((np.arange(h) + .5) * pixels.shape[0] / h).astype(np.intp)
    return pixels[y[:, None], x]


def extract(out):
    import bpy

    out = Path(io_path(out))
    cache = cache_name(out)
    if (out / cache / 'manifest.json').is_file():
        return
    temp = out / ('.textures-' + uuid.uuid4().hex)
    temp.mkdir()
    try:
        images, sizes, batches, corners, faces = {}, {}, [], [], []
        offset = total = 0
        meshes = []
        for obj in bpy.context.scene.objects:
            if obj.type != 'MESH':
                continue
            mesh = obj.data
            mesh.calc_loop_triangles()
            meshes.append((obj, sorted({t.material_index for t in mesh.loop_triangles})))
        eyes = preview_eyes(meshes) if cache == CC_EYE_CACHE else {}
        for obj, slots in meshes:
            mesh = obj.data
            uv = mesh.uv_layers.active
            faces.extend([[offset + i for i in t.vertices] for t in mesh.loop_triangles])
            for mi in slots:
                mat = mesh.materials[mi] if mi < len(mesh.materials) else None
                color = list(mat.diffuse_color) if mat else [.65, .65, .65, 1.]
                tex = mask = None
                eye = (obj.name, mi) in eyes
                if eye:
                    color, tex = eyes[obj.name, mi]
                elif mat and mat.use_nodes:
                    nodes = mat.node_tree.nodes
                    bs = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
                    inp = bs.inputs.get('Base Color') if bs else None
                    if inp is not None:
                        color = list(inp.default_value)
                        if inp.is_linked:
                            node = inp.links[0].from_node
                            if node.type == 'TEX_IMAGE':
                                tex = node.image
                    if tex and cache == CC_EYE_CACHE:
                        mask = _opacity(bs, tex)
                    if tex is None:
                        node = next((n for n in nodes if n.type == 'TEX_IMAGE' and n.image and 'shade' not in n.name.lower()), None)
                        if node:
                            tex = node.image
                key = None
                if tex and uv and tex.size[0] and tex.size[1]:
                    identity = (tex.name, mask.name if mask else None, eye)
                    key = images.get(identity)
                    if key is None:
                        w, h = tex.size
                        if mask:
                            # Preserve fine lashes even on a solid 128px base. Do not
                            # inflate every small hair tile to the full 4K mask size.
                            w, h = max(w, min(mask.size[0], 1024)), max(h, min(mask.size[1], 1024))
                        total += w * h * 4
                        if w * h * 4 > 256 * 1024**2 or total > 512 * 1024**2:
                            raise ValueError('Original character textures exceed the 256 MB/image or 512 MB/character preview limit.')
                        key = 'image' + str(len(images))
                        images[identity] = key
                        sizes[key] = [w, h]
                        pixels = _resize_uv(_rgba(tex), w, h)
                        if mask:
                            pixels[:, :, 3] = _resize_uv(_rgba(mask)[:, :, 0], w, h)
                        elif eye:
                            pixels[:, :, 3] = 255
                        np.save(temp / (key + '.npy'), pixels)
                        del pixels
                start = len(corners)
                for tri in mesh.loop_triangles:
                    if tri.material_index == mi:
                        for li in tri.loops:
                            corners.append([offset + mesh.loops[li].vertex_index, *(uv.data[li].uv if uv else (0, 0))])
                batches.append(dict(start=start, count=len(corners)-start, image=key, color=color))
            offset += len(mesh.vertices)
        faces = np.asarray(faces, np.uint32)
        with np.load(out / 'preview.npz', allow_pickle=False) as asset:
            if len(asset['vertices']) != offset or not np.array_equal(asset['faces'], faces):
                raise ValueError('Stored character geometry differs from the texture source. Reimport the character.')
        np.save(temp / 'corners.npy', np.asarray(corners, np.float32))
        metadata = dict(version=1, vertices=offset, faces_sha256=hashlib.sha256(faces.tobytes()).hexdigest(),
                        batches=batches, images=sizes)
        (temp / 'manifest.json').write_text(json.dumps(metadata), encoding='utf8')
        temp.rename(out / cache)
    finally:
        # Only this invocation's temporary directory, never a user asset.
        if temp.exists():
            shutil.rmtree(temp)
