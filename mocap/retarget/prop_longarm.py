"""Recognise a rear handle obscured by a deep, separate magazine."""

import numpy as np

from . import magazine


def _pair(lo, hi):
    """Find a central lower slab paired with a separate, narrower handle.

    All coordinates are relative to the bounding box centre, in units of
    object length. A pair alone is insufficient to identify an item.
    """
    x,y,z = (.5*(lo+hi)).T
    w,h,d = (hi-lo).T
    bottom = lo[:,1]
    middle = (abs(x)<.035)&(w>.012)&(w<.085)&(hi[:,1]>-.065)&(y<.025)
    slab = (middle & (abs(z)<.18) & (bottom<bottom.min()+.04)
            & (h>.115)&(h<.34)&(d>.045)&(d<.22)&(d>1.3*w)&(h>.8*d))
    handle = (middle & (abs(z)>.055)&(abs(z)<.365)&(bottom<-.035)
              & (h>.083)&(h<.235)&(d>.025)&(d<.135)&(d<1.10*h))
    if not slab.any() or not handle.any():
        return None
    # Prefer the largest central island over smaller plates or ribs.
    i = np.argmax(np.where(slab,w*h*d,0.))
    sign = np.where(z<0.,1.,-1.)
    gap = (z[i]-z)*sign
    handle &= ((gap>.080)&(gap<.29)&(bottom>bottom[i]+.025)
               & (gap>.5*(d[i]+d)-.015)&(h>.4*h[i]))
    if not handle.any():
        return None
    j = np.argmax(np.where(handle,w*h,0.))
    return i,j,sign[j]


def detect(v, f=None):
    """Return (horizontal points, length, grip centre, width) or None.

    All dimensions use the original units. Only trust a confirmed pair
    below a long body. Single handles, sparse sheets and welded meshes
    continue through the ordinary prop estimator.
    """
    from .prop_custom import _grip, _horizontal
    if f is None or len(f)<3:
        return None
    p,(width,height,length) = _horizontal(v)
    if not (.18*length<height<.60*length and .012*length<width<.6*height):
        return None
    # Use the same unit conventions as the importer. Work at a common
    # scale when welding positions, including FBX converted to cm or mm.
    scale = next((s for s in (1.,.01,.001) if .48<length*s<1.8),None)
    if scale is None:
        return None
    _,lo,hi = magazine._islands(p/length,f)
    pair = _pair(lo,hi)
    if pair is None:
        return None
    i,j,sign = pair
    # Reject isolated rods hung from a rail and ambiguous reverse pairs.
    # A shoulder end should extend vertically beyond a thin muzzle.
    z = sign*p[:,2]/length
    rear = np.ptp(p[z<-.38,1])
    front = np.ptp(p[z>.38,1])
    if rear<.07*length or rear<.8*front:
        return None
    if sign>0:
        # Keep the existing transform (including saved manual offsets) if
        # the ordinary estimator already places this magazine correctly.
        center,diameter = _grip(p*scale,'rifle',0.)
        if magazine._candidates(lo[i:i+1]*length*scale-center,
                                hi[i:i+1]*length*scale-center,length*scale)[0]:
            return p,length,center/scale,diameter/scale
    else:
        p[:,[0,2]] *= -1.
    center = (lo[j]+hi[j])*.5*length
    center[[0,2]] *= sign
    center[1] = lo[j,1]*length+min(.60*(hi[j,1]-lo[j,1])*length,.089/scale)
    return p,length,center,(hi[j,0]-lo[j,0])*length
