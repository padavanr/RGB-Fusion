"""Shared influence keys for viewport, IK and baked export."""
from bisect import bisect_right
import numpy as np

def weight_at(layer, frame):
    """Absolute 0..1 influence; hold either endpoint and ease between keys."""
    keys=layer.get('weight_keys')
    if not keys:
        v=layer['weight']
    elif np.isscalar(frame):
        i=bisect_right(keys,frame,key=lambda row:row[0])
        if i==0:
            v=keys[0][1]
        elif i==len(keys):
            v=keys[-1][1]
        else:
            a,b=keys[i-1:i+1]
            t=(frame-a[0])/(b[0]-a[0])
            v=a[1]+(b[1]-a[1])*t*t*(3.-2.*t)
    else:
        xy=np.asarray(keys,dtype=float)
        k=np.interp(frame,xy[:,0],np.arange(len(keys)))
        i=k.astype(int)
        t=k-i
        v=xy[i,1]+(xy[np.minimum(i+1,len(keys)-1),1]-xy[i,1])*t*t*(3.-2.*t)
    driver=layer.get('_weight_driver')
    if driver:
        return 0. if driver['mute'] else v*weight_at(driver,frame)
    return v

def enabled(layer):
    driver=layer.get('_weight_driver')
    return (not layer['mute'] and (any(w>0 for _,w in layer['weight_keys']) if layer.get('weight_keys') else bool(layer['weight']))
            and (not driver or enabled(driver)))

def weighted_layers(profile):
    """A linked generated correction follows its source's animated envelope."""
    source=None
    for layer in profile['layers']:
        if layer.get('follows_previous') and source is not None and source.get('weight_keys'):
            yield dict(layer,_weight_driver=source)
        else:
            yield layer
        source=layer

def validate_weight_keys(layer, frames):
    if 'weight_keys' not in layer:
        return
    keys=layer['weight_keys']
    if not isinstance(keys,list):
        raise ValueError('Invalid layer influence keys.')
    last=-1
    for key in keys:
        if (not isinstance(key,list) or len(key)!=2 or type(key[0]) is not int
                or not last<key[0]<frames or type(key[1]) not in (int,float) or not 0.<=key[1]<=1.):
            raise ValueError('Expected ordered influence keys [frame, weight] from 0 to 1.')
        last=key[0]
