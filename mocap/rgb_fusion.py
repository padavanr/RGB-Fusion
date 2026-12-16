"""RGB Fusion. Convert flat-hand SMPL-X local rotations into SMPL-H pose space."""
import json
from pathlib import Path
import numpy as np
from .storage import sha256, atomic_json

SOURCE = 'rgb_fusion.npz'
PREDICTION = 'fusion_prediction.pt'
TIMING = ('source_sha256','start','end','frames','fps','fps_mode','fps_num','fps_den','width','height')
# Body IDs agree through wrists. Both flat-hand arrays use index, middle,
# pinky, ring, thumb with three phalanges each, left then right.
BLEND = {3:.25,6:.5,9:.8,12:.9,13:.9,14:.9,15:1.,**{i:1. for i in range(16,52)}}


def timing(project):
    state=json.loads((project/'project.json').read_text('utf8'))
    return {k:state.get(k) for k in TIMING}


def coefficients(levels):
    if levels is None:return BLEND.copy()
    if len(levels)!=4 or any(type(v)!=int or not 0<=v<=100 for v in levels):
        raise ValueError('Expected four RGB Fusion strengths in percent.')
    groups=((3,6,9),(12,15),(13,14,16,17,18,19),range(20,52))
    return {i:BLEND[i]*strength/100 for ids,strength in zip(groups,levels) for i in ids}


def _fixed_camera(project):
    state=json.loads((project/'project.json').read_text('utf8'))
    interval=state.get('flow_options',{}).get('camera_interval')
    return interval==-1 if interval is not None else state.get('camera')=='static'


def stage_observations(ex,flow,count):
    import torch
    path=ex/'exmr_keypoints.pt'
    if not path.is_file():return None,None,None
    keypoints=torch.load(path,map_location='cpu',weights_only=True).numpy()
    if keypoints.shape!=(count,63,3):return None,None,None
    selected=keypoints[:,[[13,15,17,18,19],[14,16,20,21,22]]]
    if np.isfinite(selected).all():
        with (flow/'fusion_feet.npy').open('xb') as f:np.save(f,selected)
        body=keypoints[:,5:17]
        hands=keypoints[:,[[9,*range(23,43)],[10,*range(43,63)]]]
        return (selected,body if np.isfinite(body).all() else None,
                hands if np.isfinite(hands).all() else None)
    return None,None,None


def stage_source(ex,flow,levels=None,depth=None):
    import torch
    info=timing(ex)
    if info!=timing(flow) or sha256(ex/'input.mp4')!=sha256(flow/'input.mp4'):
        raise ValueError('RGB Fusion requires identical frames, rates and trim.')
    # The original ExMR output already has flat hands. The canonical SMPL-X
    # export subtracts the hand mean and must not be used here.
    src=ex/'exmr_results.pt'
    source=torch.load(src,map_location='cpu',weights_only=True)
    data=source['smplx_global']
    fixed=_fixed_camera(flow)
    root=data['transl'].numpy()
    orient=data['global_orient'].numpy()
    from .fusion_depth import validate_depth
    from scipy.spatial.transform import Rotation
    depth=validate_depth({"mode":"auto"} if depth is None else depth,fixed=fixed)
    camera=source['smplx_incam']['transl'].numpy()
    camera_x=camera[:,0]
    # The relative orientation supplies gravity in image-camera coordinates.
    cam_rot=Rotation.from_rotvec(source['smplx_incam']['global_orient'].numpy())
    down=-(cam_rot*Rotation.from_rotvec(orient).inv()).as_matrix()[:,:,1]
    k=source['K_fullimg'].numpy().reshape(-1,3,3)[0]
    feet,body,hands=stage_observations(ex,flow,len(root))
    if depth['mode']=='precision' and feet is None:
        raise ValueError("Precision needs ExMR foot observations.")
    for track in (root,orient,camera_x):
        if len(track)!=info['frames'] or not np.isfinite(track).all():
            raise ValueError('Invalid ExMR root motion.')
    pose=np.concatenate([data[k].numpy() for k in ('body_pose','left_hand_pose','right_hand_pose')],axis=1)
    if pose.shape!=(info['frames'],153) or not np.isfinite(pose).all():
        raise ValueError('Invalid ExMR pose.')
    with np.load(ex/'tracking.npz',allow_pickle=False) as tracking:
        with (flow/SOURCE).open('xb') as f:
            np.savez(f,pose=pose.reshape(-1,51,3),boxes=tracking['boxes'],observed=tracking['observed'],
                     root=root,orient=orient,camera_x=camera_x,camera=camera,down=down,k=k,
                     **({'feet':feet} if feet is not None else {}),
                     **({'body':body} if body is not None and fixed else {}),
                     **({'hands':hands} if hands is not None else {}))
    atomic_json(flow/'rgb_fusion.json',dict(version=8,depth=depth,fixed=fixed,timing=info,source=sha256(flow/SOURCE),
        video=sha256(flow/'input.mp4'),exmr=sha256(src),weights=coefficients(levels)))


def fuse(rot6d,pose,fps,mix=None):
    from scipy.spatial.transform import Rotation
    n=len(rot6d)
    if rot6d.shape!=(n,52,6) or pose.shape!=(n,51,3) or not np.isfinite(pose).all() or not 1<=fps<=120:
        raise ValueError('RGB Fusion pose or timing mismatch.')
    out=rot6d.copy()
    mix=BLEND if mix is None else mix
    if set(mix)!=set(BLEND) or any(not 0<=v<=1 for v in mix.values()):
        raise ValueError('Invalid RGB Fusion weights.')
    ids=np.array([i for i in BLEND if mix[i]>0],dtype=int)
    if not len(ids):return out
    weights=np.array([mix[i] for i in ids])
    for start in range(0,n,512):
        end=min(start+512,n)
        lo,hi=max(0,start-1),min(n,end+1)
        ex=Rotation.from_rotvec(pose[lo:hi,ids-1].reshape(-1,3)).as_matrix().reshape(hi-lo,-1,3,3)
        # Symmetric local SO(3) filter. No lag and no averaging across angle wraps.
        center=ex[start-lo:end-lo]
        idx=np.arange(start,end)-lo
        strength=min(.22,.18*(fps/60)**2)
        def delta(neighbor):
            return Rotation.from_matrix((center.swapaxes(-1,-2)@neighbor).reshape(-1,3,3)).as_rotvec()
        step=strength*(delta(ex[np.maximum(0,idx-1)])+delta(ex[np.minimum(hi-lo-1,idx+1)]))
        target=center@Rotation.from_rotvec(step).as_matrix().reshape(center.shape)
        a,b=rot6d[start:end,ids].reshape(end-start,-1,3,2).transpose(3,0,1,2)
        def unit(v):
            norm=np.linalg.norm(v,axis=-1,keepdims=True)
            if np.any(norm<1e-7):raise ValueError('Degenerate FlowHMR rotation.')
            return v/norm
        x=unit(a)
        y=unit(b-(x*b).sum(-1,keepdims=True)*x)
        base=np.stack([x,y,np.cross(x,y)],axis=-1)
        relative=Rotation.from_matrix((base.swapaxes(-1,-2)@target).reshape(-1,3,3)).as_rotvec()
        step=relative.reshape(end-start,-1,3)*weights[None,:,None]
        blended=base@Rotation.from_rotvec(step.reshape(-1,3)).as_matrix().reshape(base.shape)
        out[start:end,ids]=blended[...,:2].reshape(end-start,-1,6)
    return out


def stabilize_arms(rot6d,trans,rest,fps,mix,*,adaptive=True,selective=True):
    """Filter the final arm trajectories in world space with fixed segment lengths.

    Keep the pelvis, spine, legs, fingers and contact tracks as given. Arm
    directions follow centered positional targets. Preserve roll by correcting
    the filtered frame with the shortest swing, then return to local space.
    """
    from scipy.spatial.transform import Rotation
    from scipy.ndimage import gaussian_filter1d
    n=len(rot6d)
    if n<3 or not (mix[16] or mix[20]):return rot6d
    if (trans.shape!=(n,3) or rest.shape[0]<22 or rest.shape[1:]!=(3,) or
            not np.isfinite(trans).all() or not np.isfinite(rest[:22]).all()):
        raise ValueError('Invalid RGB Fusion arm geometry.')
    parents=(-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19)
    chain=(0,3,6,9,13,14,16,17,18,19,20,21)
    out=rot6d.copy()
    sigma=max(.55,fps*.035)
    radius=round(3*sigma)
    halo=2*radius+2 if adaptive else radius
    context=2.5*sigma
    if adaptive and selective:
        # Include the extra convolution in the block overlap.
        halo+=round(3*context)

    def smooth(x,width=sigma):
        # Odd reflection preserves linear velocity at the ends of the clip.
        padded=np.pad(x,[(halo,halo)]+[(0,0)]*(x.ndim-1),mode='reflect',reflect_type='odd')
        return gaussian_filter1d(padded,width,axis=0,truncate=3.)[halo:-halo]

    def unit(v):
        return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)

    def rotation(v):
        return Rotation.from_rotvec(v).as_matrix()

    def log(matrix):
        return Rotation.from_matrix(matrix).as_rotvec()

    for start in range(0,n,512):
        end=min(start+512,n)
        lo,hi=max(0,start-halo),min(n,end+halo)
        core=slice(start-lo,end-lo)
        a,b=rot6d[lo:hi,:22].astype(float).reshape(hi-lo,22,3,2).transpose(3,0,1,2)
        x=unit(a)
        z=unit(np.cross(x,b))
        local=np.stack([x,np.cross(z,x),z],axis=-1)
        world={0:local[:,0]}
        points={0:trans[lo:hi]+rest[0]}
        for j in chain[1:]:
            p=parents[j]
            world[j]=world[p]@local[:,j]
            points[j]=points[p]+world[p]@(rest[j]-rest[p])
        activity={}
        if adaptive:
            # Measure each wrist relative to the shoulders in metres. Convert
            # acceleration to a 50 ms velocity change to catch reversals.
            # Fade in over 0.5-1.5 m/s, sharing one gain across each arm.
            chest=(points[16]+points[17])*.5
            drives=[]
            for side in range(2):
                track=smooth(points[20+side]-chest)
                vel=np.gradient(track,axis=0)*fps
                acc=np.gradient(vel,axis=0)*fps
                drive=np.hypot(np.linalg.norm(vel,axis=1),.05*np.linalg.norm(acc,axis=1))
                drives.append(drive)
            for side,drive in enumerate(drives):
                u=np.clip((drive-.5),0,1)
                if selective:
                    other=drives[1-side]
                    # Sustained two-handed motion uses the baseline filter.
                    # Compare over a wider window to avoid frame-to-frame switching.
                    dominance=smooth(drive-2*other,context)
                    reach=np.linalg.norm(points[20+side]-points[16+side],axis=1)
                    extension=np.gradient(smooth(reach))*fps
                    # Keep a quick extension even with a moving guard hand.
                    thrust=np.clip((extension-.2)/.35,0,1)*np.clip((1.2-other)/.4,0,1)
                    u*=np.maximum(np.clip(dominance/.35,0,1),thrust)
                activity[side]=np.clip(smooth(u*u*(3-2*u)),0,1)
        def filtered(x,side):
            mean=smooth(x)
            if not adaptive:return mean
            # Recover part of the detail lost to smoothing without mixing
            # the noisy raw track back into the result.
            sharp=mean+(.85 if selective else .8)*(mean-smooth(x,sigma*np.sqrt(2)))
            gain=activity[side].reshape((-1,)+(1,)*(x.ndim-1))
            return mean+gain*(sharp-mean)
        adjusted={9:world[9]}
        origin={9:points[9]}
        for j in chain[4:]:
            p=parents[j]
            origin[j]=origin[p]+adjusted[p]@(rest[j]-rest[p])
            base=adjusted[p]@local[:,j]
            weight=mix[j]
            if not weight:
                adjusted[j]=base
                continue
            # Project a centered mean back onto SO(3), including near +/- pi.
            side=j-13 if j<16 else j%2
            u,_,vh=np.linalg.svd(filtered(world[j],side))
            u[:,:,2]*=np.linalg.det(u@vh)[:,None]
            goal=u@vh
            if j<20:
                child=j+3 if j<16 else j+2
                direction=unit(goal@(rest[child]-rest[j]))
                target=unit(filtered(points[child],side)-origin[j])
                axis=np.cross(direction,target)
                angle=np.arctan2(np.linalg.norm(axis,axis=1),(direction*target).sum(1))
                goal=rotation(unit(axis)*angle[:,None])@goal
            change=log(base.transpose(0,2,1)@goal)
            # Bound a single-frame correction on cuts or unreliable poses.
            limit=(1+(np.linalg.norm(change,axis=1)/.14)**4)**(-.25)
            change*=limit[:,None]*weight
            if lo==0:change[0]=0
            if hi==n:change[-1]=0
            corrected=local[:,j]@rotation(change)
            adjusted[j]=adjusted[p]@corrected
            out[start:end,j]=corrected[core,:,:2].reshape(end-start,6)
    return out


def publish(project,emit):
    import torch
    from .flow_backend import load_tensor,save_tensor,validate_motion
    meta=json.loads((project/'rgb_fusion.json').read_text('utf8'))
    info=timing(project)
    if (info!=meta['timing'] or sha256(project/SOURCE)!=meta['source']
            or sha256(project/'input.mp4')!=meta['video']):
        raise ValueError('RGB Fusion source changed. Start a new Fusion take.')
    raw=load_tensor(project/'flow_prediction.pt')
    validate_motion(raw,info['frames'])
    with np.load(project/SOURCE,allow_pickle=False) as ex, np.load(project/'tracking.npz',allow_pickle=False) as flow:
        a,b=ex['boxes'],flow['boxes']
        valid=ex['observed'].astype(bool).reshape(-1)&flow['observed'].astype(bool).reshape(-1)
        if a.shape!=b.shape or not valid.any() or not np.allclose(a[valid],b[valid],atol=3):
            raise ValueError('RGB Fusion: actor tracks disagree. Use a single visible actor.')
        emit('info',message='RGB Fusion: blending ExMR upper body with FlowHMR support and root')
        mix={int(i):v for i,v in meta['weights'].items()}
        result=fuse(raw['rot6d'][0].numpy(),ex['pose'],info['fps'],mix)
        # Versions 1..4 retain their original numerical paths. Schema 5 is Fusion 4, schema 6 adds depth calibration, 7 arm contact, 8 free flight and finger retention.
        legs=meta['version'] in (5,6,7,8)
        if legs:
            root,orient=ex['root'],ex['orient']
            fixed=_fixed_camera(project)
            camera_x=ex['camera_x'] if fixed and meta['fixed'] else None
            if meta['version'] in (6,7,8):
                evidence=dict(camera=ex['camera'],down=ex['down'],k=ex['k'],keypoints=ex.get('feet'))
            if meta['version']==8:
                torso=ex.get('body')
                hands=ex.get('hands')
            visible=valid & (np.maximum(a[:,3],b[:,3]) < info['height']*.98)
    if legs or (meta['version'] in (2,3,4) and (mix[16] or mix[20])):
        from .models import BY_KEY
        from flowhmr.core.bodymodels.smpl_skeleton import SMPLSkeleton
        emit('info',message='RGB Fusion: stabilizing world-space arm and wrist motion')
        body=SMPLSkeleton(model_path=str(BY_KEY['smplh'].path))
        with torch.inference_mode():
            rest=body.compute_j_shaped(raw['shapes'].reshape(1,16))[0].numpy()
        result=stabilize_arms(result,raw['trans'][0].numpy(),rest,info['fps'],mix,
                              adaptive=meta['version']>=3,selective=meta['version']>=4)
        if legs and visible.mean()>=.5 and 'foot_contacts' in raw:
            from .fusion_support import support
            emit('info',message='RGB Fusion: blending travel, solving support pivots and flight')
            result,travel=support(result,raw['trans'][0].numpy(),rest,info['fps'],
                                  raw['foot_contacts'][0].numpy(),root,orient,visible,camera_x)
            raw['trans']=torch.from_numpy(travel[None])
            for k in ('smooth_root_pos','pelvis_world'):raw.pop(k,None)
        elif legs:
            emit('info',message='RGB Fusion: partial coverage or missing contacts, using FlowHMR legs')
        if meta['version'] in (6,7,8):
            from .fusion_depth import calibrate_travel,model_height,preserve_support
            stature=model_height(BY_KEY['smplh'].path,raw['shapes'].numpy())
            travel,report=calibrate_travel(meta['depth'],fixed=fixed,travel=raw['trans'][0].numpy(),
                pose=result,rest=rest,contacts=raw['foot_contacts'][0].numpy() if 'foot_contacts' in raw else None,
                fps=info['fps'],size=(info['width'],info['height']),valid=valid,stature=stature,**evidence)
            result=preserve_support(result,raw['trans'][0].numpy(),travel,rest,
                raw['foot_contacts'][0].numpy() if 'foot_contacts' in raw else None,visible,info['fps'])
            raw['trans']=torch.from_numpy(travel[None])
            for name in ('smooth_root_pos','pelvis_world'):raw.pop(name,None)
            raw['fusion_depth']=report
            emit('info',message=f"RGB Fusion · {report['mode']} · X ×{report['scale_x']:.3f}, Z ×{report['scale_z']:.3f}")
        if meta['version'] in (7,8):
            from .fusion_collision import correct_arm_collisions
            result,collision=correct_arm_collisions(result,raw['trans'][0].numpy(),rest,info['fps'])
            raw['fusion_collision']=collision
            emit('info',message=f"RGB Fusion · arm contact correction · {collision['affected_frames']} frames")
        if meta['version']==8:
            from .fusion_grip import hold_fingers
            from .fusion_hand_contact import correct_hand_contacts
            from .fusion_flight import correct_flight
            result,grip=hold_fingers(result,hands,a,valid,(info['width'],info['height']),info['fps'])
            raw['fusion_grip']=grip
            result,hand=correct_hand_contacts(result,raw['trans'][0].numpy(),rest,info['fps'],raw['shapes'].numpy())
            raw['fusion_hand_contact']=hand
            travel,flight=correct_flight(result,raw['trans'][0].numpy(),rest,info['fps'],
                fixed=fixed and meta['fixed'],body=torso,boxes=a,visible=valid,
                contacts=raw['foot_contacts'][0].numpy() if 'foot_contacts' in raw else None,
                camera=evidence['camera'],k=evidence['k'],size=(info['width'],info['height']),
                precision=meta['depth']['mode']=='precision')
            raw['trans']=torch.from_numpy(travel[None])
            raw['fusion_flight']=flight
            if flight['intervals']:
                emit('info',message=f"RGB Fusion · jump trajectory · {len(flight['intervals'])} jumps")
    elif meta['version'] not in (1,2,3,4):
        raise ValueError('Unsupported RGB Fusion version.')
    raw['rot6d']=torch.from_numpy(result[None])
    raw['body_rot6d']=raw['rot6d'][:,:,1:]
    raw.pop('local_joints_positions',None)
    validate_motion(raw,info['frames'])
    save_tensor(project/PREDICTION,raw)
