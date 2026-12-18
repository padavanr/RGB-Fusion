"""Screen-sized object-space controls shared by the prop and hand sockets."""
import math

import numpy as np
from PySide6.QtCore import QLineF, QPointF, Qt
from PySide6.QtGui import QColor, QPen

from .retarget.full_body_ik import _turn
from .retarget.prop_motion import _rotation


COLORS = ('#ff706e','#73e38a','#66aaff','#b5c8de')
_phi = np.linspace(0.,2*math.pi,97)
_circle = np.column_stack((np.cos(_phi),np.sin(_phi)))


def euler(matrix, reference):
    """Choose the closest equivalent XYZ channels, including at a vertical Y axis."""
    m = matrix
    c = math.hypot(m[0,0],m[1,0])
    y = math.atan2(-m[2,0],c)
    if c < 1.e-8:
        z = math.radians(reference[2])
        x = math.atan2(-m[1,2],m[1,1])+math.copysign(1.,y)*z
    else:
        x = math.atan2(m[2,1],m[2,2])
        z = math.atan2(m[1,0],m[0,0])
    choices = np.rad2deg([[x,y,z],[x+math.pi,math.pi-y,z+math.pi]])
    distances = np.linalg.norm((choices-reference+180.)%360.-180.,axis=1)
    return (choices[distances.argmin()]+180.)%360.-180.


def _segment(line,cursor):
    delta = np.diff(line,axis=0)
    offset = cursor-line[:-1]
    fraction = (offset*delta).sum(1)/np.maximum(1.e-9,(delta*delta).sum(1))
    distance = np.linalg.norm(offset-np.clip(fraction,0.,1.)[:,None]*delta,axis=1)
    i = int(distance.argmin())
    return distance[i],delta[i]


class Gizmo:
    """Freeze the pivot, basis and projection at mouse down. Never integrate Euler deltas."""
    def __init__(self,scene,rotate):
        self.rotate = rotate
        self.lines = []
        self.axis = None
        self.amount = 0.
        pivot = scene.markers[scene.selection]
        self.origin,depth = scene.project(pivot)
        if depth <= .04:
            return
        self.radius = min(94.,.16*min(scene.width(),scene.height()))
        self.focal = .5*scene.height()/math.tan(math.radians(20))
        self.scale = self.radius*depth/self.focal
        self.axes = scene.control_axes.copy()
        self.eye,self.camera = scene.camera()
        self.offset = pivot-self.eye
        self.middle = np.array([scene.width(),scene.height()])*.5
        for i in range(3):
            if rotate:
                plane = self.axes[:,[(i+1)%3,(i+2)%3]]
                world = pivot+self.scale*(_circle@plane.T)
            else:
                world = pivot+self.scale*np.array([[0.],[1.]])*self.axes[:,i]
            pts,z = scene.project(world)
            self.lines.append((pts,z[:-1]<=depth))
        if rotate:
            self.lines.append((self.origin+1.16*self.radius*_circle,np.ones(len(_phi)-1,bool)))

    def hit(self,point):
        hits = []
        for axis,(line,_) in enumerate(self.lines):
            distance,tangent = _segment(line,point)
            if distance<=7. and np.linalg.norm(tangent)>.25:
                hits.append((distance,axis,tangent))
        if hits:
            return min(hits,key=lambda hit:hit[0])[1:]
        return None,None

    def paint(self,painter,hover):
        selected = self.axis if self.axis is not None else hover
        for i,(line,front) in enumerate(self.lines):
            color = QColor('#ffdc58' if i==selected else COLORS[i])
            for lit in (False,True):
                color.setAlpha(255 if lit or not self.rotate else 100)
                painter.setPen(QPen(color,3.3 if i==selected else 2.,Qt.SolidLine,Qt.RoundCap))
                seg = [QLineF(*a,*b) for a,b,show in zip(line,line[1:],front) if lit==bool(show)]
                if seg:
                    painter.drawLines(seg)
            if not self.rotate:
                painter.drawText(QPointF(*line[-1])+QPointF(3,-3),'XYZ'[i])
        if self.axis is not None and self.rotate:
            painter.setPen(QColor('#ffe497'))
            tag = 'XYZ'[self.axis] if self.axis<3 else '◯'
            painter.drawText(QPointF(*self.origin)+QPointF(9,24),f'{tag}  {self.amount:+.1f}°')

    def _angle(self,xy):
        if np.linalg.norm(xy-self.origin)<.08*self.radius:
            return None
        if self.axis==3:
            x,y = xy-self.origin
            return math.atan2(y,x)
        # Ray intersection in the frozen plane, including perspective.
        x,y = (xy-self.middle)/self.focal
        ray = self.camera.T @ [x,-y,1.]
        dot = self.normal @ ray
        if abs(dot)<1.e-6:
            return None
        vector = ray*((self.normal @ self.offset)/dot)-self.offset
        if np.linalg.norm(vector)<.04*self.scale:
            return None
        return math.atan2(vector@self.axes[:,(self.axis+2)%3],vector@self.axes[:,(self.axis+1)%3])

    def start(self,xy,axis,tangent):
        self.axis = axis
        self.start_xy = xy
        self.last_xy = xy
        self.tangent = tangent/max(1.e-8,np.linalg.norm(tangent))
        self.accumulated = 0.
        if not self.rotate:
            self.ratio = 100.*self.scale/max(.22*self.radius,np.linalg.norm(tangent))
            return
        self.normal = self.axes[:,axis] if axis!=3 else self.camera[2]
        self.edge = abs(self.normal @ self.offset)<.2*np.linalg.norm(self.offset)
        self.previous = self._angle(xy)

    def move(self,xy,snap=False):
        distance = (xy-self.start_xy)@self.tangent
        if not self.rotate:
            return self.axes[:,self.axis]*(distance*self.ratio)
        if self.edge:
            self.accumulated = distance/self.radius
        else:
            angle = self._angle(xy)
            if angle is not None:
                # The polar angle is undefined through the pivot. Reacquire on
                # the other side instead of applying an accidental half turn.
                distance,_ = _segment(np.array([self.last_xy,xy]),self.origin)
                if self.previous is not None and distance>.08*self.radius:
                    self.accumulated += (angle-self.previous+math.pi)%(2*math.pi)-math.pi
            self.previous = angle
            self.last_xy = xy
        degrees = math.degrees(self.accumulated)
        self.amount = 15.*round(degrees/15.) if snap else degrees
        axis = self.axes.T@self.normal
        return _turn(axis*math.radians(self.amount))


def rotated(start,delta):
    return euler(_rotation(start)@delta,start)
