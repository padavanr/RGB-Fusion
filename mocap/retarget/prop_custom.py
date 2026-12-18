"""Path-free, bounded, static coloured meshes for the editor and Blender.

All input is Y-up. Long-handled items are fitted to local +Y, horizontal
ones to +Z. This is a geometric initial guess. An authored placement may
correct the model without changing the saved animation or its grip sockets.
"""
import base64
from functools import lru_cache
import zlib

import numpy as np


MAX_VERTICES = 60_000
MAX_TRIANGLES = 90_000
MAX_ENCODED = 3_000_000


def _check(v,f,c):
    if (v.ndim!=2 or v.shape[1]!=3 or not 3<=len(v)<=MAX_VERTICES or
            f.ndim!=2 or f.shape[1]!=3 or not 1<=len(f)<=MAX_TRIANGLES or
            c.shape!=v.shape or v.dtype.kind not in 'iuf' or c.dtype.kind not in 'iuf' or
            f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=len(v) or
            not np.isfinite(v).all() or not np.isfinite(c).all() or c.min()<0 or c.max()>1):
        raise ValueError('Invalid prop vertices, colours or triangles.')
    # A two-sided plane is useful. A collapsed line or point is not.
    a,b,d = v.astype(float,copy=False)[f].transpose(1,0,2)
    if not np.any(np.cross(b-a,d-a)):
        raise ValueError('The prop has no visible surface.')


def pack(vertices, faces, colors):
    """Pack float positions, triangle indices and per-vertex sRGB, no external references."""
    v,f,c = map(np.asarray,(vertices,faces,colors))
    _check(v,f,c)
    with np.errstate(over='ignore'):
        v = v.astype('<f4',copy=False)
    if not np.isfinite(v).all():
        raise ValueError('Invalid prop coordinates.')
    # uint16 is sufficient for all allowed indices. The entire binary record
    # is at most 1,980,000 bytes, even with full-precision vertex colours.
    raw = v.tobytes()+f.astype('<u2',copy=False).tobytes()+c.astype('<f4',copy=False).tobytes()
    data = base64.b64encode(zlib.compress(raw)).decode('ascii')
    custom = dict(version=1,vertices=len(v),triangles=len(f),data=data)
    validate(custom)
    return custom


def _key(custom):
    if (type(custom) is not dict or set(custom)!={'version','vertices','triangles','data'}
            or type(custom['version']) is not int or custom['version']!=1
            or type(custom['vertices']) is not int or not 3<=custom['vertices']<=MAX_VERTICES
            or type(custom['triangles']) is not int or not 1<=custom['triangles']<=MAX_TRIANGLES
            or type(custom['data']) is not str or not 0<len(custom['data'])<=MAX_ENCODED):
        raise ValueError('Invalid custom prop record.')
    return custom['vertices'],custom['triangles'],custom['data']


@lru_cache(maxsize=3)
def _decode(n,m,data):
    size = 24*n+6*m
    try:
        compressed = base64.b64decode(data,validate=True)
        if base64.b64encode(compressed).decode('ascii')!=data:
            raise ValueError('Invalid base64 encoding.')
        reader = zlib.decompressobj()
        raw = reader.decompress(compressed,size+1)
    except (ValueError,zlib.error) as error:
        raise ValueError('Cannot read prop data.') from error
    if len(raw)!=size or not reader.eof or reader.unused_data or reader.unconsumed_tail:
        raise ValueError('Invalid prop data size or trailing payload.')
    v = np.frombuffer(raw,'<f4',count=3*n).reshape(n,3)
    f = np.frombuffer(raw,'<u2',count=3*m,offset=12*n).reshape(m,3)
    c = np.frombuffer(raw,'<f4',count=3*n,offset=12*n+6*m).reshape(n,3)
    _check(v,f,c)
    return v,f,c


def validate(custom):
    """Raise ValueError on an invalid, malformed or oversized mesh."""
    _decode(*_key(custom))
    return True


def _bounds(points):
    lo,hi = points.min(0),points.max(0)
    return (lo+hi)*.5,hi-lo


def _horizontal(v):
    """Keep authored up and turn the main horizontal dimension towards +Z."""
    up = np.array([0.,1.,0.])
    # A planar principal direction also handles a Y-up model saved at an
    # arbitrary yaw. Prefer an axis-aligned model if its fit is as good.
    xyz = v-v.mean(0)
    flat = xyz[:,[0,2]]
    vec = np.linalg.eigh(flat.T @ flat)[1][:,-1]
    direct = np.eye(2)[np.argmax(np.ptp(flat,axis=0))]
    if abs(vec @ direct)>.997:
        vec = direct
    forward = np.array([vec[0],0.,vec[1]])
    p = xyz @ np.column_stack((np.cross(up,forward),up,forward))
    center,span = _bounds(p)
    p -= center
    bottom = p[p[:,1]<-.21*span[1]]
    if len(bottom) and np.median(bottom[:,2])>0.:
        p[:,[0,2]] *= -1.
    return p,span


def _shaft(v):
    """Use the longest axis with a right-handed frame, including tilted rods."""
    xyz = v-v.mean(0)
    direction = np.linalg.eigh(xyz.T @ xyz)[1][:,-1]
    main = np.eye(3)[np.argmax(np.ptp(v,axis=0))]
    if abs(main @ direction)>.997 or np.ptp(xyz @ direction)<.95*np.ptp(xyz @ main):
        direction = main
    if direction @ main<0.:
        direction = -direction
    side = np.array([1.,0.,0.]) if abs(direction[0])<.9 else np.array([0.,-1.,0.])
    normal = np.cross(side,direction)
    normal /= np.linalg.norm(normal)
    points = xyz @ np.column_stack((np.cross(direction,normal),direction,normal))
    points -= _bounds(points)[0]
    return points


def _head(p):
    """Locate a guard or a broad end from the centreline and radial profile."""
    length = np.ptp(p[:,1])
    radial = p[:,[0,2]]-np.median(p[:,[0,2]],axis=0)
    radii = np.linalg.norm(radial,axis=1)
    wide = radii>.80*radii.max()
    at = .5+float(np.median(p[wide,1]))/length if wide.any() else .5
    bulge = radii.max()>max(.028*length,1.8*np.median(radii))
    return at,bulge


def _kind(v):
    # A narrow base displaced from the long upper portion suggests a
    # horizontal item. A centred uniform shaft remains a staff.
    p,(width,height,length) = _horizontal(v)
    low = p[p[:,1]<-.21*height]
    if (height>0 and length>.5*height and width<.65*height and len(low)
            and np.median(low[:,2])<-.10*length and np.ptp(low[:,2])<.78*length):
        return 'pistol' if length<2.35*height else 'rifle'
    p = _shaft(v)
    at,bulge = _head(p)
    if bulge:
        if .19<at<.81:
            return 'sword'
        return 'hammer' if np.ptp(p[:,[0,2]],axis=0).max()>.24*np.ptp(p[:,1]) else 'torch'
    return 'staff'


def _padded(p,faces):
    """Distinguish a foam sword's narrow handle from a symmetric staff.

    Sample actual triangle sections. A long padded sleeve often has no
    vertices between the two rims, unlike the heavily textured handle.
    """
    length = np.ptp(p[:,1])
    span = np.ptp(p[:,[0,2]],axis=0)
    if not (.02*length < span.min() and span.max() < .10*length
            and span.max()<1.15*span.min()):
        return None
    y = p[faces,1]
    lo,hi = y.min(1),y.max(1)
    widths = []
    for level in (-.43,-.39,-.34,-.13,0.,.13,.34,.39,.43):
        h = level*length
        section = p[faces[(lo<h)&(hi>=h)]]
        a = section.reshape(-1,3)
        b = np.roll(section,-1,axis=1).reshape(-1,3)
        cross = (a[:,1]<h)!=(b[:,1]<h)
        a,b = a[cross],b[cross]
        if len(a)<6:
            return None
        points = a+(b-a)*((h-a[:,1])/(b[:,1]-a[:,1]))[:,None]
        size = np.ptp(points[:,[0,2]],axis=0)
        if size.max()>1.13*size.min() or size.min()<=0.:
            return None
        widths.append(size.mean())
    # Only one end may be narrow. The other end must match the middle,
    # excluding a tapered rod and a two-ended padded sparring staff.
    reverse = widths[0]>widths[-1]
    values = np.array(widths[::-1] if reverse else widths)
    handle,blade = values[:3],values[3:]
    if (handle.max()<1.12*handle.min() and blade.max()<1.10*blade.min()
            and 1.24*handle.max()<blade.min()<2.1*handle.min()):
        if reverse:
            p[:,[0,1]] *= -1.
        # This band was measured inside the narrow handle in both
        # directions. Keep the two hand positions below the sleeve.
        center = np.array([0.,-.39*length,0.])
        return center,float(np.median(handle))
    return None


def _orient(v,kind):
    if kind in ('rifle','pistol'):
        p,span = _horizontal(v)
        if span[2]<.1*span[1]:
            # A long model saved vertically would otherwise inflate enormously.
            p = _shaft(v)[:,[0,2,1]]
            p[:,1] *= -1.
            return p,np.ptp(p[:,2])
        return p,span[2]
    if kind not in ('staff','sword','torch','hammer'):
        raise ValueError('Unknown prop type.')
    p = _shaft(v)
    at,bulge = _head(p)
    if bulge and ((kind=='sword' and at>.5) or (kind in ('hammer','torch') and at<.5)):
        p[:,[0,1]] *= -1.
    return p,np.ptp(p[:,1])


def _grip(p,kind,spacing):
    center,span = _bounds(p)
    if kind in ('rifle','pistol'):
        # Search the lower part near the expected primary hand. Accessories
        # and a second grip farther along the object must not pull it forward.
        z = (-.2 if kind=='rifle' else -.3)*span[2]
        low = p[(p[:,1]<-.19*span[1]) & (abs(p[:,2]-z)<.18*span[2])]
        if not len(low):
            return np.array([0.,-.10*span[1],z]),.032
        base = np.median(low,axis=0)
        shaft = low[(abs(low[:,2]-base[2])<.042)&(low[:,1]>low[:,1].min()+.018)]
        mid,dims = _bounds(shaft if len(shaft)>=4 else low)
        mid[1] = low[:,1].min()+min(.45*span[1],.099 if kind=='pistol' else .089)
        return mid,dims[0]
    sample = center[1]
    if kind=='sword' and span[1]<.50 and spacing==10.:
        # A short trainer has one handle. Centre the leading palm on the
        # grip below the guard, compensating for its nominal half spacing.
        at,bulge = _head(p)
        grip = span[1]*(at if bulge and .13<at<=.5 else .46)
        sample = -.5*span[1]+.5*grip
        center[1] = sample-spacing*.005
    elif kind!='staff':
        # The socket is just above the base. Maintain clearance for both
        # hands even if a decorative guard or pommel is unusually large.
        sample = center[1] = min(0.,-.5*span[1]+.09+spacing*.005)
    target = p[abs(p[:,1]-sample)<min(.075,.12*span[1])]
    if not len(target):
        target = p[abs(p[:,1]-sample)<=abs(p[:,1]-sample).min()+.002]
    mid,dims = _bounds(target)
    center[[0,2]] = mid[[0,2]]
    return center,min(dims[0],dims[2])


def _support(points,diameter,length):
    # Look for several similar cross sections along the expected second
    # grip. Use one vote per section, independent of vertex tessellation.
    x,y,z = points.T
    radius = np.hypot(x,y-.065)
    same = ((abs(radius-.5*diameter)<max(.002,.12*diameter)) &
            (z>=.14) & (z<=.49))
    sections,counts = np.unique(np.round(z[same],3),return_counts=True)
    sections = sections[counts>=5]
    if len(sections)>=3 and np.ptp(sections)>=.065:
        return float(np.clip(np.median(sections)*100.,22.,38.))
    return float(np.clip(.33*length,22.,38.))


@lru_cache(maxsize=4)
def _analyse(key):
    """Recognise once per mesh. Share the oriented points across placement edits."""
    from . import bow, prop_longarm
    v,f,_ = _decode(*key)
    v = v.astype(float)
    detected = bow.detect(v,f)
    if detected is not None:
        p,length,center,diameter = detected
        return 'staff',p,length,(center,diameter),'bow'
    detected = prop_longarm.detect(v,f)
    if detected is not None:
        p,length,center,diameter = detected
        return 'rifle',p,length,(center,diameter),'longarm'
    kind = _kind(v)
    p,length = _orient(v,kind)
    if kind=='staff':
        seat = _padded(p,f)
        if seat is not None:
            return 'sword',p,length,seat,'padded'
    return kind,p,length,None,None


def _layout(custom,kind):
    key = _key(custom)
    layout = _analyse(key)
    if kind is None or layout[0]==kind:
        return layout
    # Respect an explicitly chosen style and older profiles.
    p,length = _orient(_decode(*key)[0].astype(float),kind)
    return kind,p,length,None,None


def suggest(custom,kind=None):
    """Return one valid set of editor dimensions, preserving the requested style."""
    kind,p,length,seat,feature = _layout(custom,kind)
    if length<=0.:
        raise ValueError('The model has no extent in the selected direction.')
    gun = kind in ('pistol','rifle')
    lo,hi,default = {'pistol':(16.,32.,22.),'rifle':(78.,125.,96.)}.get(kind,(10.,300.,120.))
    # Prefer authored metres. Unitless OBJ exports may instead use cm or mm.
    sizes = [length*s for s in (100.,1.,.1)]
    cm = next((s for s in sizes if lo<=s<=hi),None)
    if cm is None:
        cm = min(sizes,key=lambda x:abs(np.log(x/default)))
        if cm<lo*.5 or cm>hi*2.:
            cm = default
    # Preserve the physical scale of FBX imports. Rounding centimetres to a
    # single decimal here used to resize every vertex on load and export.
    cm = round(float(np.clip(cm,lo,hi)),5)
    factor = .01*cm/length
    p = p*factor
    if seat is not None:
        center,diameter = seat[0]*factor,seat[1]*factor
    if feature in ('padded','bow'):
        spacing = 10.
    elif gun:
        if seat is None:
            center,diameter = _grip(p,kind,0.)
        spacing = _support(p-center,diameter,cm) if kind=='rifle' else 0.
    else:
        at,bulge = _head(p)
        grip = at*cm-19.4 if kind=='sword' and bulge and .10<at<.5 else .16*cm
        spacing = 10. if cm<38. else float(np.clip(grip,10.,min(38.,cm-28.)))
        _,diameter = _grip(p,kind,spacing)
    spacing = round(spacing,1)
    bounds = (24.,46.) if gun else (12.,70.)
    mm = np.clip(diameter*1000. if diameter>0 else 32.,*bounds)
    result = dict(kind=kind,length_cm=cm,diameter_mm=round(float(mm),1),spacing_cm=spacing)
    if feature=='bow':
        result['rigid_bow'] = True
    return result


def aligned(prop):
    """Return a uniformly resized model with the estimated grip at the local origin."""
    _,f,c = _decode(*_key(prop['custom']))
    kind,p,length,seat,_ = _layout(prop['custom'],prop['kind'])
    size = prop['length_cm']*.01
    if length<=0. or not .10<=size<=3.:
        raise ValueError('Invalid prop length.')
    factor = size/length
    p = p*factor
    center = seat[0]*factor if seat is not None else _grip(p,kind,prop['spacing_cm'])[0]
    return (p-center).astype(np.float32),f.astype(np.uint32),c.copy()
