"""Lightweight, metre-scale props shared by the editor and Blender.

The origin is the centre of the grip. Rod props extend along +Y. For the
rifle and pistol +Y points up and +Z forward. Each triangle uses a single
sRGB colour, including the bevels and the helical wrap.
"""
import numpy as np


# Preview sRGB, metallic, roughness, emission strength.
FINISH = {
    'Steel':   ('a2b9cb', .82, .29, 0.),
    'Edge':    ('e5f3fc', .88, .20, 0.),
    'Iron':    ('425469', .69, .36, 0.),
    'Fuller':  ('68849b', .82, .31, 0.),
    'Gold':    ('efb95b', .82, .24, 0.),
    'Bronze':  ('97602f', .74, .34, 0.),
    'Enamel':  ('108d97', .36, .17, 0.),
    'Wood':    ('925334', .02, .55, 0.),
    'Leather': ('603833', .01, .61, 0.),
    'Binding': ('37232a', .01, .72, 0.),
    'Ember':   ('f04a18', .00, .68, 1.2),
    'Flame':   ('ff962d', .00, .56, 1.8),
    'Core':    ('ffe597', .00, .44, 2.4),
    'Slate':   ('354457', .28, .52, 0.),
    'Rubber':  ('202d3f', .04, .78, 0.),
    'Shell':   ('c6d6dc', .34, .31, 0.),
    'Signal':  ('ff8637', .18, .34, 0.),
    'Aqua':    ('55e3d4', .22, .30, .28),
}
COLORS = np.array([list(bytes.fromhex(c)) for c,*_ in FINISH.values()],np.float32)/255.


def _circle(n):
    angle = np.arange(n)*2.*np.pi/n
    return np.column_stack((np.cos(angle),np.sin(angle)))


_BOX = np.array([(1,.70),(.70,1),(-.70,1),(-1,.70),(-1,-.70),(-.70,-1),(.70,-1),(1,-.70)])


class _Mesh:
    def __init__(self):
        self.vertices, self.faces, self.paint = [], [], []

    def part(self, rings, materials, *, section=16, axis='Y', center=0., edges=None, slant=0.):
        """Join closed XZ outlines. Rows hold Y, X/Z radii, optional X/Z offsets."""
        x,z = (_circle(section) if isinstance(section,int) else section).T
        n = len(x)
        base = len(self.vertices)
        for level,row in enumerate(rings):
            y,rx = row[:2]
            rz = row[2] if len(row)>2 else rx
            dx,dz = row[3:] if len(row)>3 else (0.,0.)
            slope = slant if 0<level<len(rings)-1 else 0.
            points = np.column_stack((dx+rx*x,y+slope*z,dz+rz*z))
            if axis=='Z':
                points = np.column_stack((points[:,0],center-points[:,2],points[:,1]))
            elif axis=='X':
                points = np.column_stack((points[:,1],center-points[:,0],points[:,2]))
            self.vertices.extend(points)
        bands = ([materials]*(len(rings)-1) if isinstance(materials,str) else materials)
        for k,material in enumerate(bands):
            for j in range(n):
                a = base+k*n+j
                b = base+k*n+(j+1)%n
                self.faces.extend(((a,a+n,b+n),(a,b+n,b)))
                self.paint.extend([edges[j] if edges else material]*2)
        for start,material,first in ((base,bands[0],True),(base+n*(len(rings)-1),bands[-1],False)):
            c = len(self.vertices)
            self.vertices.append(np.mean(self.vertices[start:start+n],axis=0))
            for j in range(n):
                a,b = start+j,start+(j+1)%n
                self.faces.append((a,b,c) if first else (b,a,c))
                self.paint.append(material)

    def arrays(self):
        # Split only colour boundaries. A material slot and preview vertex
        # colour then agree for every corner of every exported triangle.
        rgb = {k:i for i,k in enumerate(FINISH)}
        code = np.array([rgb[k] for k in self.paint])
        joined = np.asarray(self.faces)*len(rgb)+code[:,None]
        ids,indices = np.unique(joined,return_inverse=True)
        return (np.asarray(self.vertices,np.float32)[ids//len(rgb)],
                indices.reshape(-1,3).astype(np.uint32),COLORS[ids%len(rgb)])


def _grip(mesh,h,r,extension=0.):
    # Recessed seams keep the raised leather at the measured contact radius.
    limit = h-.023
    turns = np.clip(round((2*limit+extension)/(.8*r)),6,24)
    levels = np.linspace(-limit,limit+extension,turns+1)
    pitch = levels[1]-levels[0]
    rows = [(-h+.014,.94*r)]
    bands = []
    for y in levels[:-1]:
        rows.extend([(y,.96*r),(y+.12*pitch,r),(y+.92*pitch,r)])
        bands.extend(['Binding','Leather','Leather'])
    rows.append((h+extension-.014,.94*r))
    bands.append('Binding')
    mesh.part(rows,bands,slant=.26*pitch)
    for sign in (-1,1):
        collar = [(h-.021,1.02*r),(h-.018,1.13*r),(h-.012,1.13*r),
                  (h-.009,1.24*r),(h-.004,1.24*r),(h,1.06*r)]
        colors = ['Gold','Iron','Bronze','Gold','Bronze']
        if sign < 0:
            collar = [(-y,w) for y,w in collar[::-1]]
            colors.reverse()
        elif extension:
            collar = [(y+extension,w) for y,w in collar]
        mesh.part(collar,colors)


def _stud(mesh,y,r,depth):
    mesh.part([(-depth,.80*r),(-.92*depth,r),(.92*depth,r),(depth,.80*r)],
              ['Gold','Bronze','Gold'],axis='X',center=y,section=8)
    mesh.part([(-1.16*depth,.38*r),(-depth,.68*r),(depth,.68*r),(1.16*depth,.38*r)],
              'Enamel',axis='X',center=y,section=8)


def _sword(mesh,h,r,end):
    reach = end-h
    guard = min(.021,.12*reach)
    span = min(.142,.075+2.6*r)
    # Swept quillons and an octagonal inset boss.
    mesh.part([(span*z,guard*w,guard*t,0.,guard*b) for z,w,t,b in
               [(-1.,.53,.39,.72),(-.92,.74,.57,.53),(-.82,.53,.42,.26),
                (-.34,.72,.64,-.10),(0.,1.1,.94,0.),(.34,.72,.64,-.10),
                (.82,.53,.42,.26),(.92,.74,.57,.53),(1.,.53,.39,.72)]],
              ['Gold','Bronze','Gold','Iron','Iron','Gold','Bronze','Gold'],
              section=_BOX,axis='Z',center=h)
    _stud(mesh,h,1.3*guard,1.19*guard)
    # The central channel, raised ridges, main bevel and bright edges use
    # actual facets on both sides, visible even with flat viewport shading.
    outline = np.array([(.60,-.14),(.60,.14),(1.,.24),(.64,.74),(0.,1.),
                        (-.64,.74),(-1.,.24),(-.60,.14),(-.60,-.14),
                        (-1.,-.24),(-.64,-.74),(0.,-1.),(.64,-.74),(1.,-.24)])
    edges = ['Fuller','Edge','Steel','Edge','Edge','Steel','Iron']*2
    width = np.clip(.027*reach+.007,.018,.041)
    mesh.part([(h+reach*t,.16*width*s,width*s) for t,s in
               [(0.,.54),(.046,1.),(.16,.88),(.78,.70),(.93,.43),(1.,.016)]],
              'Steel',section=outline,edges=edges)


def _staff(mesh,h,r,end):
    # Offset the grip towards the butt. A centre grip would drive the
    # entire trailing half through the torso during a forward thrust.
    tail = min(.033,.25*(end-h))
    for sign in (-1,1):
        extent = h+tail if sign<0 else 2.*end-h-tail
        tip = min(.066,.68*(extent-h))
        a,b = sorted((sign*(h-.0005),sign*(extent-tip+.0005)))
        mesh.part([(a,.87*r),(b,.87*r)],'Wood')
        rings = [(extent+tip*t,r*w) for t,w in
                 [(-1.,.89),(-.92,1.08),(-.79,1.08),(-.75,1.),(-.36,1.),
                  (-.32,1.11),(-.18,1.11),(-.14,1.21),(-.07,1.21),(0.,.84)]]
        bands = ['Gold','Bronze','Gold','Enamel','Gold','Iron','Gold','Steel','Gold']
        if sign<0:
            rings = [(-v,radius) for v,radius in rings[::-1]]
            bands.reverse()
        mesh.part(rings,bands,section=12)


def _hammer(mesh,h,r,end):
    depth = min(.34*(end-h),max(.051,3.8*r),.088)
    y = end-depth
    mesh.part([(h-.0005,.89*r),(y-1.42*depth+.0005,.98*r)],'Wood')
    mesh.part([(y-1.42*depth,.98*r),(y-1.27*depth,1.34*r),(y-depth,1.41*r),
               (y-.88*depth,1.53*r)],['Bronze','Iron','Gold'],section=12)
    # A chamfered steel head with two striking faces and a central socket.
    profile = [(-2.28,.68,.77),(-2.18,.82,.91),(-1.95,.82,.91),(-1.68,.64,.71),
               (-.83,.56,.63),(-.72,.79,.96),(-.57,.79,.96),(0.,.83,1.)]
    half = ['Edge','Steel','Fuller','Iron','Bronze','Gold','Steel']
    mesh.part([(depth*z,depth*w,depth*t) for z,w,t in profile+[(-z,w,t) for z,w,t in profile[-2::-1]]],
              half+half[::-1],axis='Z',center=y,section=_BOX)
    _stud(mesh,y,.66*depth,.97*depth)


def _torch(mesh,h,r,end):
    span = min(.34,(end-h)*.68)
    y = end-span
    w = min(.063,.19*span)
    mesh.part([(h-.0005,.87*r),(y+.0005,min(.81*r,.55*w))],'Wood')
    mesh.part([(y+span*t,w*s) for t,s in
               [(0.,.56),(.06,.68),(.11,.68),(.24,1.05),(.26,1.11),(.31,1.11),(.33,.90)]],
              ['Bronze','Gold','Iron','Bronze','Gold','Iron'],section=12)
    # A solid emissive flame silhouette with three staggered tongues.
    for sign,height,spread,color in [(0,1.,.83,'Core'),(-1,.78,.47,'Flame'),(1,.87,.41,'Flame')]:
        mesh.part([(y+t*span,w*s,w*s,dx*w,dz*w) for t,s,dx,dz in
                   [(.29,.55,0.,.25*sign),(.38,spread,.11,.5*sign),
                    (.49,spread*1.08,-.13,.91*sign),(.65,spread*.64,-.23,1.05*sign-.16),
                    (height,spread*.028,.19,.89*sign+.43)]],
                  ['Ember','Flame',color,'Flame'],section=9)


def _shell(mesh, rows, paint, section=_BOX):
    """Chamfered silhouette sampled from the side as (Z, bottom, top, half width)."""
    mesh.part([(z,w,.5*(top-bottom),0.,-.5*(top+bottom))
               for z,bottom,top,w in rows],paint,section=section,axis='Z')


def _badge(mesh, depth, y, z, height, width, paint, sweep=0.):
    """A pair of raised, swept colour panels on the two flat sides."""
    shape = _BOX.copy()
    shape[:,1] += shape[:,0]*sweep
    for sign in (-1,1):
        rows = [(sign*(depth+d),height*s,width*s,0.,z)
                for d,s in [(-.002,1.),(.0006,1.),(.0016,.85)]]
        mesh.part(rows[::sign],paint,section=shape,axis='X',center=y)


def _handhold(mesh, radius, clearance=0.):
    # Keep the entire contact zone on the cylinder used by the hand solver.
    # The inset colour bands have no raised edges that could catch fingers.
    rows = [(-.089,.94),(-.086,1.04),(-.084,1.04),(-.081,1.),(-.076,1.),
            (-.051,1.),(-.041,1.),(-.034,1.),(-.027,1.),(-.020,1.),(-.013,1.),
            (-.006,1.),(.001,1.),(.008,1.),(.015,1.),(.022,1.),(.029,1.),
            (.036,1.),(.043,1.),(.050,1.),(.073,1.)]
    mesh.part([(y,radius*s) for y,s in rows],
              ['Slate','Iron','Slate','Signal','Rubber','Rubber']+['Slate','Rubber']*7,
              section=24)
    # Flare only beyond the two ends of the contact cylinder. Shift the
    # upper lip towards the front to accommodate the shortest silhouette.
    mesh.part([(.071,radius,radius,0.,0.),(.074,.98*radius,.024,0.,.002),
               (.078,.021,.036,0.,.009),(.082,.019,.041,0.,.013)],
              ['Slate','Iron','Slate'],section=16)
    # One solid decorative arch. Its two stems clear the front of the palm.
    arch = [(.067,.073,.085,.009),(.068,.050,.085,.009),
            (.069,.038,.071,.009),(.072,.029,.045,.008),
            (.079,.023,.033,.008),(.087,.022,.030,.008),
            (.096,.024,.033,.008),(.103,.030,.044,.008),
            (.106,.039,.078,.009),(.110,.075,.088,.010)]
    _shell(mesh,[(z+clearance,lo,hi,w) for z,lo,hi,w in arch],
                ['Iron','Slate','Fuller','Steel','Fuller','Fuller','Iron','Slate','Iron'])


def _pistol(mesh, length, radius):
    _handhold(mesh,radius,clearance=.009)
    # Two interlocking sweeps and a contrasting, solid front face.
    _shell(mesh,[(-.030,-.095,-.087,.014),(-.024,-.099,-.082,.019),
                 (.019,-.099,-.082,.019),(.028,-.097,-.084,.017),
                 (.037,-.092,-.087,.012)],['Iron','Slate','Iron','Signal'])
    _badge(mesh,.019,-.090,.001,.003,.015,'Fuller',.20)
    _shell(mesh,[(length*z,lo,hi,w) for z,lo,hi,w in [
        (-.185,.078,.093,.015),(-.14,.072,.095,.020),(.25,.072,.095,.020),
        (.32,.075,.095,.018),(.64,.076,.094,.017),(.75,.080,.094,.012)]],
        ['Iron','Slate','Iron','Slate','Iron'])
    _shell(mesh,[(length*z,lo,hi,w) for z,lo,hi,w in [
        (-.20,.094,.112,.016),(-.16,.087,.121,.021),(.02,.087,.121,.021),
        (.045,.087,.121,.021),(.60,.087,.121,.021),(.69,.090,.116,.019),
        (.72,.090,.116,.019),(.775,.091,.114,.017)]],
        ['Iron','Fuller','Signal','Shell','Steel','Signal','Slate'])
    for z in (-.11,-.06,-.01):
        _badge(mesh,.021,.104,z*length,.010,.012*length,'Rubber',.68)
    _badge(mesh,.021,.104,.40*length,.006,.14*length,'Slate',.16)
    _badge(mesh,.0226,.104,.45*length,.002,.055*length,'Aqua',.16)
    _badge(mesh,.020,.080,.13*length,.003,.075*length,'Fuller',-.24)
    mesh.part([(.77*length,.011),(.793*length,.011),(.80*length,.009)],
              ['Iron','Signal'],section=12,axis='Z',center=.102)
    _shell(mesh,[(length*z,lo,hi,w) for z,lo,hi,w in [
        (-.15,.120,.127,.013),(-.12,.120,.130,.013),(-.05,.120,.130,.012),
        (.00,.120,.122,.008)]],['Aqua','Slate','Iron'])


def _rifle(mesh, length, radius, spacing):
    _handhold(mesh,radius)
    # A tapered shoulder silhouette. The back face is centred at Y = 7 cm.
    back,front = -.30*length,.70*length
    _shell(mesh,[(back,.014,.126,.019),(back+.008,.010,.130,.025),
                 (back+.021,.010,.130,.025),(back+.025,.014,.126,.022)],
                ['Iron','Rubber','Signal'])
    _shell(mesh,[(back+.023,.019,.122,.021),(back+.041,.020,.124,.022),
                 (back*.70,.049,.124,.022),(back*.50,.079,.121,.020),
                 (-.059,.083,.118,.018)],['Iron','Fuller','Shell','Slate'])
    _badge(mesh,.022,.087,.782*back,.008,-.064*back,'Slate',.32)
    _shell(mesh,[(back*.92,.117,.127,.018),(back*.86,.115,.134,.021),
                 (back*.62,.115,.134,.021),(back*.55,.116,.123,.015)],
                ['Iron','Slate','Iron'])
    # Separate the forward support from the tall central body and keep
    # a free envelope around the palm, even at minimum spacing.
    _shell(mesh,[(-.072,.086,.123,.017),(-.048,.072,.137,.026),
                 (.099,.072,.137,.026),(.109,.035,.137,.026),
                 (.127,.035,.137,.026),(.146,.048,.132,.020)],
                ['Fuller','Slate','Slate','Iron','Fuller'])
    _shell(mesh,[(.105,.060,.094,.020),(.109,-.010,.087,.020),
                 (.113,-.054,.078,.020),(.137,-.066,.072,.020),
                 (.145,-.060,.047,.016)],['Iron','Slate','Slate','Iron'])
    _badge(mesh,.020,.000,.125,.036,.007,'Fuller',.70)
    _badge(mesh,.020,-.046,.125,.005,.011,'Signal')
    _badge(mesh,.026,.102,.033,.020,.069,'Shell',.11)
    _badge(mesh,.0276,.103,.015,.007,.033,'Slate',.19)
    _badge(mesh,.0292,.103,-.002,.003,.011,'Aqua',.2)
    for z in (.068,.081):
        _badge(mesh,.0276,.102,z,.012,.004,'Signal',.78)
    _shell(mesh,[(-.052,.130,.147,.020),(-.033,.132,.163,.023),
                 (.036,.132,.163,.023),(.055,.132,.146,.019)],
                ['Iron','Slate','Fuller'])
    _badge(mesh,.023,.149,.001,.006,.018,'Aqua',-.15)

    # The support socket lies on Z, in contrast to the vertical rear handle.
    start,stop = spacing-.073,spacing+.095
    mesh.part([(.130,radius), (start,radius), (start+.004,radius),
               (spacing-.055,radius),(spacing,radius),(spacing+.055,radius),
               (stop-.004,radius),(stop,radius)],
              ['Iron','Signal','Slate','Rubber','Rubber','Slate','Signal'],
              section=24,axis='Z',center=.065)
    # Arch above the front hand. Vary length without stretching the grip.
    cap = max(stop+.020,front-.168)
    _shell(mesh,[(.132,.121,.140,.020),(.157,.122,.150,.021),
                 (cap-.026,.122,.150,.021),(cap,.121,.141,.017)],
                ['Steel','Shell','Fuller'])
    _shell(mesh,[(stop-.001,.051,.129,.017),(stop+.013,.050,.136,.020),
                 (stop+.029,.058,.134,.020),(stop+.045,.110,.132,.014)],
                ['Iron','Slate','Fuller'])
    for z in np.linspace(.18,cap-.052,4):
        _badge(mesh,.021,.136,z,.008,.010,'Slate',.42)
    mesh.part([(cap-.022,.012),(front-.071,.012),(front-.063,.016),
               (front-.052,.016),(front-.045,.019),(front-.013,.019),
               (front-.007,.019),(front,.015)],
              ['Iron','Steel','Slate','Iron','Slate','Signal','Fuller'],
              axis='Z',center=.123)


def _builtin(prop):
    kind = prop['kind']
    if kind in ('pistol','rifle'):
        diameter,spacing,length = (prop[key] for key in ('diameter_mm','spacing_cm','length_cm'))
        if not (24<=diameter<=46 and (16<=length<=32 and spacing==0 if kind=='pistol'
                                     else 78<=length<=125 and 22<=spacing<=38)):
            raise ValueError('Invalid prop geometry.')
        mesh = _Mesh()
        if kind=='pistol':
            _pistol(mesh,length*.01,diameter*.0005)
        else:
            _rifle(mesh,length*.01,diameter*.0005,spacing*.01)
        return mesh.arrays()
    build = {'sword':_sword,'staff':_staff,'hammer':_hammer,'torch':_torch}.get(kind)
    r = prop['diameter_mm']*.0005
    h = prop['spacing_cm']*.005+.09
    length = prop['length_cm']*.01
    if (build is None or not .006<=r<=.035 or not h>=.09 or not 2*h<length
            or not np.isfinite(length)):
        raise ValueError('Invalid prop geometry.')
    mesh = _Mesh()
    # Keep both palm centres and the two ends of the sword fixed. Borrow
    # room for the leading thumb from the blade, including on short props.
    extension = min(.026,.26*(length-2*h)) if kind=='sword' else 0.
    _grip(mesh,h,r,extension)
    build(mesh,h+extension,r,length*.5 if kind=='staff' else length-h)
    return mesh.arrays()


def placement_key(placement):
    """Canonical model-only placement, independent of animated wrist offsets."""
    if not isinstance(placement,dict):
        raise ValueError('Invalid prop placement.')
    scale = placement.get('scale')
    if type(scale) not in (int,float) or not .01<=scale<=100.:
        raise ValueError('Invalid prop scale.')
    for key,limit in [('angles',180.),('offset_cm',500.)]:
        values = placement.get(key)
        if (not isinstance(values,(list,tuple)) or len(values)!=3 or
                not all(type(x) in (float,int) and -limit<=x<=limit for x in values)):
            raise ValueError('Invalid prop placement.')
    return scale,tuple(placement['angles']),tuple(placement['offset_cm'])


def geometry(prop):
    """Return local positions, triangle indices and sRGB colours."""
    if 'custom' in prop:
        from .prop_custom import aligned
        v,f,c = aligned(prop)
    else:
        v,f,c = _builtin(prop)
    if 'placement' in prop:
        from .prop_motion import _rotation
        scale,angles,offset = placement_key(prop['placement'])
        v = (v @ (_rotation(angles)*scale).T + np.asarray(offset)*.01).astype(np.float32)
    return v,f,c


def display_geometry(prop):
    """Rotate only the visible rigid mesh about its model origin, not its sockets."""
    v,f,c = geometry(prop)
    if 'model_angles' in prop:
        from .prop_motion import _rotation
        pivot = np.asarray(prop.get('placement',{}).get('offset_cm',[0.]*3))*.01
        v = ((v-pivot) @ _rotation(prop['model_angles']).T + pivot).astype(np.float32)
    return v,f,c
