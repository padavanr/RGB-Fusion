"""One prop per character take. Grip events are stored with the editable clip."""

from .retarget import prop_motion as motion


def change(keys, frame, hand):
    events = {f:v for f,v in keys}
    if hand is None:
        if frame:
            events.pop(frame,None)
    else:
        events[frame] = hand
    # Keep later keys, including a deliberate return to the original grasp.
    return [[f,events[f]] for f in sorted(events)]


def staff_relaxation_available(prop):
    return bool(prop and prop.get('kind')=='staff' and prop.get('motion')=='follow'
                and 'custom' in prop and prop.get('stabilize',True)
                and not (prop.get('rigid_bow') or {'track','bow','joint_sockets'}.intersection(prop)))


def release_at(prop, frame, frames, *, resting=True, arc=None, physical=False):
    """frame is the zero-based first fully free frame; drop_frame is last held."""
    updated = dict(prop)
    for name in ('drop_frame','resting','settle','manual_release','throw_arc','physical_release'):
        updated.pop(name,None)
    if frame is not None:
        if type(frame) is not int or not 1<=frame<frames:
            raise ValueError('Choose the first free frame after at least one held frame.')
        updated.update(drop_frame=frame-1,resting=resting,manual_release=True)
        if arc is not None:
            updated['throw_arc'] = dict(arc)
        if physical:
            updated['physical_release'] = True
    return motion.validate(updated,frames)


def apply(editor, prop):
    old = editor.profile.get('prop')
    if prop==old:
        return
    if prop:
        motion.validate(prop,editor.n)
        motion._hands(editor.anchors,prop)
    editor.record()
    if prop:
        editor.profile.pop('prop_removed',None)
        editor.profile['prop'] = prop
        if editor.has_handle:
            prop['restore_grip'] = old.get('restore_grip',False) if old else editor.locks['grip']
            editor.locks['grip'] = False
    else:
        editor.profile.pop('prop',None)
        if not editor.standalone:
            editor.profile['prop_removed'] = True
        if old.get('restore_grip') and editor.has_handle:
            editor.locks['grip'] = True
    if editor.standalone and any(layer.get('gaits') for layer in editor.profile['layers']):
        editor.contacts_changed()
    else:
        editor.sync()


def with_reload(prop,event):
    """Keep automatic handling only when the mesh and the grip schedule agree."""
    from .retarget import magazine
    if not event:
        return prop
    updated = dict(prop,reload=event)
    try:
        magazine.validate(updated,len(updated['track']['samples']))
    except (ValueError,KeyError):
        updated.pop('reload',None)
    return updated


def fit_bow(editor,prop,hand=None):
    """The new grip keeps the original mesh rigid. Old animated takes remain readable."""
    from .retarget import bow
    if prop.get('rigid_bow'):
        hand = hand or bow.grip_hand(editor.anchors,prop)
        return motion.validate(dict(prop,keys=[[0,hand]]),editor.n)
    data = bow.analyze(editor.anchors,prop,editor.fps,None,hand=hand)
    return motion.validate(dict(prop,bow=data,keys=[[0,data['hand']]]),editor.n)


def imported(editor,custom,previous=None):
    """A deliberate import starts a fresh hand-driven prop, never an old video axis."""
    from .retarget.prop_custom import suggest
    from .prop_autogrip import capture_grip
    prop = dict(custom=custom,surface_fit=True,grip_solver=3,**suggest(custom),
                motion='follow',angles=[0.]*3,offset_cm=[0.]*3,stance=False,keys=[[0,'right']])
    if prop.get('rigid_bow'):
        return fit_bow(editor,prop)
    first = capture_grip(editor.anchors,prop,editor.fps)[0][1]
    # The estimate selects a lead, but never invents support-hand keys.
    # Users can place explicit two-hand/handoff keys on the timeline.
    prop['keys'] = [[0, first.removeprefix('both_')]]
    from .retarget.blade_grip import short_blade, reverse_grip
    if short_blade(prop):
        prop['reverse_grip'] = reverse_grip(editor.anchors,prop)
    return motion.validate(prop,editor.n)


def upgrade(prop):
    """Migrate older absolute grip edits into deltas from each fitted seat."""
    if not prop or 'custom' not in prop or prop.get('surface_fit'):
        return prop
    import numpy as np
    from .retarget.prop_snap import snap
    updated = dict(prop,surface_fit=True,grips={})
    lead = int(prop['keys'][0][1].endswith('right'))
    for j,key in enumerate(('left','right')):
        if key not in prop.get('grips',{}):
            continue
        old = motion.socket_frame(prop,j,lead)
        seat,_ = snap(prop,j,lead,old)
        base = motion.socket_frame(updated,j,lead)
        r = seat[:3,:3] @ base[:3,:3].T
        x = np.arctan2(r[2,1],r[2,2])
        y = np.arctan2(-r[2,0],np.hypot(r[2,1],r[2,2]))
        z = np.arctan2(r[1,0],r[0,0])
        updated['grips'][key] = dict(angles=np.rad2deg([x,y,z]).tolist(),
              offset_cm=np.clip((seat[:3,3]-base[:3,3])*100.,-150.,150.).tolist())
    return updated


def edit(editor):
    from .prop_position import Position
    box = Position(editor,editor,editor.profile.get('prop'))
    try:
        box.exec()
    finally:
        box.release()
        box.deleteLater()
