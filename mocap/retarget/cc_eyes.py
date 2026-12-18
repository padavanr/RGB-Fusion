"""Flatten Character Creator eye layers for the opaque viewport shader only."""
import re
from collections import defaultdict


def _layer(name, *, on_eye=False):
    # FBX namespaces and Blender's duplicate suffix are not part of the role.
    name = re.sub(r'\.\d{3,}$', '', name.rsplit(':', 1)[-1].lower())
    name = re.sub(r'[_ -]', '', name)
    prefix = r'(?:ccbase|rlstd|std)' + ('?' if on_eye else '')
    match = re.fullmatch(prefix + r'([lr]?)(eyeocclusion|tearline|cornea|eye)([lr]?)', name)
    if match:
        before, layer, after = match.groups()
        if not (before and after):
            return layer, before or after
    return None


def has_cc_mesh(meshes):
    """Include split eyes and CC body meshes with merged material slots."""
    for mesh in meshes:
        if isinstance(mesh, dict):
            name = str(mesh.get('name', '')).rsplit(':', 1)[-1]
            if _layer(name) or re.fullmatch(r'CC_Base_Body(?:\.\d{3,})?', name, re.I):
                return True
    return False


def _color_image(node, *, linked=False):
    if node.type != 'TEX_IMAGE' or not node.image:
        return None
    image = node.image
    name = image.name + ' ' + re.split(r'[/\\]', image.filepath)[-1]
    name = name.lower()
    if re.search(r'normal|opacity|rough|metal|specular|gloss|occlusion|alpha|mask|bump|height|'
                 r'displace|transparen|(?:^|[_. -])(?:ao|orm|nrm|n|rgh)(?:$|[_. -])', name):
        return None
    # FBX can mark Cornea_Diffuse as Non-Color when it also drives Alpha.
    named_color = re.search(r'diffuse|albedo|base[ _-]?colou?r|[_. -]d[_. -]', name)
    if not named_color and (not linked or image.colorspace_settings.is_data):
        return None
    return image if min(image.size) > 0 else None


def _appearance(mat):
    color = list(mat.diffuse_color) if mat else [.65, .65, .65, 1.]
    if not mat or not mat.use_nodes:
        return color, None
    nodes = mat.node_tree.nodes
    bs = next((node for node in nodes if node.type == 'BSDF_PRINCIPLED'), None)
    base = bs.inputs.get('Base Color') if bs else None
    if base is not None:
        color = list(base.default_value)
        if base.is_linked and base.links[0].from_socket.name == 'Color':
            image = _color_image(base.links[0].from_node, linked=True)
            if image is not None:
                return color, image
    for node in nodes:
        image = _color_image(node)
        if image is not None:
            return color, image
    return color, None


def preview_eyes(meshes):
    """Return preview-only (color, image) overrides for slots with actual triangles."""
    hidden = ([0., 0., 0., 0.], None)
    overrides = {}
    pairs = defaultdict(lambda: defaultdict(list))
    for obj, slots in meshes:
        mesh = obj.data
        shape = _layer(obj.name) or _layer(mesh.name)
        for index in slots:
            mat = mesh.materials[index] if index < len(mesh.materials) else None
            layer = _layer(mat.name, on_eye=bool(shape)) if mat else None
            key = obj.name, index
            if any(part and part[0] in ('eyeocclusion', 'tearline') for part in (shape, layer)):
                overrides[key] = hidden
                continue
            if not layer and shape and shape[1] and len(slots) == 1:
                # Split left/right meshes can retain only the object's CC name.
                layer = shape
            if not layer:
                continue
            kind, side = layer
            # A character may have separate meshes per layer. Without an explicit
            # side, only match slots on the same mesh.
            side = side or (shape and shape[1])
            pairs[('side', side) if side else ('mesh', obj.name)][kind].append(key)
            overrides[key] = _appearance(mat)
    for layers in pairs.values():
        if len(layers['eye']) != 1 or len(layers['cornea']) != 1:
            continue
        eye, cornea = layers['eye'][0], layers['cornea'][0]
        color, image = overrides[eye]
        if image is None:
            overrides[eye] = color, overrides[cornea][1]
        overrides[cornea] = hidden
    return overrides
