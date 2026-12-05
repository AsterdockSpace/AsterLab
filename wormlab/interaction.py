"""Projected 3D manipulation handles and picking for the native scene viewport."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
from PySide6.QtCore import QPointF,QRectF,Qt,Signal
from PySide6.QtGui import QColor,QPainter,QPen,QPolygonF
from PySide6.QtCore import QPoint
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QSizePolicy,QWidget

from .i18n import tr
from .rendering import EYE_WIDTH,EYE_HEIGHT
from .surfaces import resolved_obstacles,surface_layout


class EyeCanvas(QWidget):
    """Window onto the end-camera image that the scene canvas draws beneath.

    This widget only opens that window and adds a display-only reticle, so the
    sensor image reaches the screen without leaving the GPU or being tinted.
    With the docking assist at work it also marks, on the display only, where
    the anchor's seat lies in the picture and how far off its line the end is.
    """
    #: Where the seat is in the picture, as fractions of its width and height, with the figures to show; None for no mark.
    alignment=None
    _gpu_active=False

    def image_rect(self):
        scale=min(self.width()/EYE_WIDTH,self.height()/EYE_HEIGHT)
        width,height=EYE_WIDTH*scale,EYE_HEIGHT*scale
        return QRectF((self.width()-width)/2,(self.height()-height)/2,width,height)

    def paintEvent(self,event):
        painter=QPainter(self);painter.fillRect(self.rect(),QColor("#080e12"))
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
        painter.fillRect(self.image_rect(),Qt.GlobalColor.transparent)
        if not self._gpu_active:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            self.draw_gpu(painter)
        painter.end()

    def draw_gpu(self,painter):
        painter.setPen(QPen(QColor("#70efd0"),1))
        x,y=self.width()/2,self.height()/2
        painter.drawLine(QPointF(x-9,y),QPointF(x+9,y))
        painter.drawLine(QPointF(x,y-9),QPointF(x,y+9))
        mark=self.alignment
        if mark is not None:
            image=self.image_rect();painter.setPen(QPen(QColor("#70efd0" if mark["on_line"] else "#ffb454"),1.5))
            if mark["pixel"] is not None:
                seat=QPointF(image.left()+mark["pixel"][0]*image.width(),image.top()+mark["pixel"][1]*image.height())
                painter.drawEllipse(seat,7,7);painter.drawLine(QPointF(x,y),seat)
            painter.drawText(QPointF(image.left()+6,image.bottom()-6),mark["text"])


class SceneCanvas(QOpenGLWidget):
    """The overview, drawn by the view straight into this widget's framebuffer."""
    pose_edited=Signal(object)
    anchor_selected=Signal(str)
    observer_manipulated=Signal(str)
    painted_frames=0

    def __init__(self,view,controller):
        super().__init__()
        self._view=None;self.view=view;self.controller=controller
        self.eye=None;self.hud_painter=None
        self.rotation_keys=False;self.turning=None;self.clean=False
        # While a past instant is shown: where the free end was over the kept history, and which instant is shown.
        self.trail=None
        #: What whoever is driving has in mind next, if it has said: points in the frame of the supporting end, and whether they end in asking for the lock.
        self.intent=None
        #: Whether the dashed outline of where the host first stood is drawn, and which joint, if any, is marked on the arm.
        self.show_initial_host=True;self.joint=None
        self.object_mode="target";self.manipulation="translate"
        # Whose axes the handles lie along and turn about: "end", those of what is being led, which turn with it; or "scene", which stay put.
        self.handle_frame="end"
        self.selected_anchor=controller.selected_anchor_id
        self.handles={};self.anchor_hits={}
        self.drag=None;self.last=None
        self.setMinimumSize(440,280)
        self.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

    @property
    def view(self):return self._view

    @view.setter
    def view(self,view):
        view.host=self;view.resize(self.width(),self.height())
        self._view=view

    def activate(self):
        """Make this widget's GL context current for the view."""
        if not self.isValid():self.grabFramebuffer()
        self.makeCurrent()

    def initializeGL(self):
        # Qt replaces the context when the widget moves to another window.
        self.context().aboutToBeDestroyed.connect(self._release_view)

    def _release_view(self):
        self.makeCurrent();self._view.release();self.doneCurrent()

    def resizeGL(self,width,height):
        if self._view.resize(self.width(),self.height()):self.drag=None

    def pose(self):
        if self.object_mode=="anchor":
            return self.controller.scene.anchor(self.selected_anchor).pose.copy()
        return self.controller.target.copy()

    def project(self,point):
        # Scene points ride on the host; the camera looks at the world.
        host=self.controller.physics.host_pose()
        p=self.view.project(host[:3,:3] @ np.asarray(point)+host[:3,3])
        return None if p is None else p[:2]

    def _paint_facing(self,painter,pose,colour,length):
        """Which way a pose faces: an arrow along its own Z, and a short mark along its own X."""
        origin=self.project(pose[:3,3]);tip=self.project(pose[:3,3]+pose[:3,2]*length);side=self.project(pose[:3,3]+pose[:3,0]*length*.45)
        if origin is None or tip is None or side is None:return
        painter.setPen(QPen(colour,2));painter.setBrush(colour)
        painter.drawLine(QPointF(*origin),QPointF(*tip))
        along=tip-origin;size=float(np.linalg.norm(along))
        if size>6:
            along/=size;across=np.array([-along[1],along[0]])
            painter.drawPolygon(QPolygonF([QPointF(*tip),QPointF(*(tip-along*9+across*4)),QPointF(*(tip-along*9-across*4))]))
        painter.setPen(QPen(colour,1));painter.drawLine(QPointF(*origin),QPointF(*side))

    def axes(self,pose):
        """The three directions the handles lie along, as columns in the scene frame."""
        return np.asarray(pose,dtype=float)[:3,:3].copy() if self.handle_frame=="end" else np.eye(3)

    def _paint_turns(self,painter,centre,colors,axes):
        """Which way each rotation key turns the target, about the handles' axes.

        The arcs keep the same size on screen at any zoom. While a key is held
        only its axis is drawn, with the direction in use made bold.
        """
        keys=(("D","A"),("Q","E"),("W","S"))
        host=self.controller.physics.host_pose();seen=self.view.project(host[:3,:3] @ centre+host[:3,3])
        if seen is None:return
        radius=64*seen[2]/self.view.calibration()["intrinsics"][1][1]
        held=self.turning is not None and bool(np.any(self.turning))
        for axis,color in enumerate(colors):
            active=float(self.turning[axis]) if held else 0.
            if held and not active:continue
            first=axes[:,(axis+1)%3];second=axes[:,(axis+2)%3]
            # A quarter turn each way from the same start; the positive key follows the right-hand rule.
            for sign,key in zip((1,-1),keys[axis]):
                points=[self.project(centre+radius*(np.cos(t)*first+np.sin(t)*second)) for t in np.linspace(np.deg2rad(18)*sign,np.deg2rad(100)*sign,21)]
                if any(point is None for point in points):continue
                lit=active*sign>0
                painter.setPen(QPen(QColor(color),4 if lit else 1.5));painter.setBrush(QColor(color))
                painter.drawPolyline(QPolygonF([QPointF(*point) for point in points]))
                tip=points[-1];along=tip-points[-3];size=float(np.linalg.norm(along))
                if size>1e-6:
                    along/=size;across=np.array([-along[1],along[0]]);head=12 if lit else 8
                    painter.drawPolygon(QPolygonF([QPointF(*(tip+along*head*.4)),QPointF(*(tip-along*head*.6+across*head*.45)),QPointF(*(tip-along*head*.6-across*head*.45))]))
                    painter.drawText(QPointF(*(tip+along*14-np.array([4,-4]))),("Ctrl+" if held else "")+key)

    def _paint_intent(self,painter):
        """What a policy does next, and nothing it did not say: a dot for each of its coming actions, where it would take the free end, ending in a ring where it asks for the lock."""
        intent=self.intent
        if intent is None or not self.view.ready:return
        amber=QColor("#ffb347");c=self.controller
        support=c.anchor;places=[self.project(support[:3,:3] @ point+support[:3,3]) for point in intent["points"]]
        places=[QPointF(*place[:2]) for place in places if place is not None]
        if len(places)<2:return
        # One dot to an action still to come: how close they stand shows how fast it means to go.
        painter.setPen(Qt.PenStyle.NoPen);painter.setBrush(amber)
        for place in places[1:-1]:painter.drawEllipse(place,3.2,3.2)
        painter.setPen(QPen(amber,2))
        last=places[-1];painter.setBrush(Qt.BrushStyle.NoBrush if intent["clamp"] else amber);painter.drawEllipse(last,7 if intent["clamp"] else 3.5,7 if intent["clamp"] else 3.5)

    def _paint_joint(self,painter):
        """Which joint of the arm the pointer is over on the joint display: a ring round it and its name."""
        if self.joint is None or not self.view.ready:return
        physics=self.controller.physics;place=self.view.project(physics.data.xpos[physics.model.body(f"motor_housing_{self.joint+1}").id])
        if place is None:return
        colour=QColor("#ffe08a");painter.setBrush(QColor(255,224,138,45));painter.setPen(QPen(colour,2.5));painter.drawEllipse(QPointF(place[0],place[1]),24,24)
        painter.setPen(colour);painter.drawText(QPointF(place[0]+28,place[1]+5),f"J{self.joint+1}")

    def _paint_trail(self,painter):
        """The free end's path over the history kept: bright up to the instant shown, faint after it."""
        if self.trail is None or not self.view.ready:return
        points,shown=self.trail
        # All of it at once, as project() does for one point: the path rides on the host, the camera looks at the world.
        host=self.controller.physics.host_pose();camera,fy=self.view._camera_projection()
        local=(points @ host[:3,:3].T+host[:3,3]-camera[:3,3]) @ camera[:3,:3]
        seen=local[:,2]>.001;depth=np.where(seen,local[:,2],1.)
        pixels=np.column_stack([self.view.width/2+fy*local[:,0]/depth,self.view.height/2+fy*local[:,1]/depth])
        # The free end changes at every handover; the path is not joined across one, nor across a stretch behind the camera.
        breaks=np.ones(len(points),bool);breaks[1:]=(np.linalg.norm(np.diff(points,axis=0),axis=1)>.05)|~seen[:-1]
        visible=seen.tolist();breaks=breaks.tolist();places=pixels.tolist()
        for first,last,colour in ((0,shown,QColor(255,224,160,220)),(shown,len(points)-1,QColor(255,224,160,70))):
            painter.setPen(QPen(colour,1.6));run=[]
            def draw():
                if len(run)>1:painter.drawPolyline(QPolygonF([QPointF(*pixel) for pixel in run]))
            for i in range(first,last+1):
                if not visible[i]:continue
                if breaks[i] and i>first:draw();run=[]
                # A step smaller than a pixel adds nothing to the line.
                if not run or abs(places[i][0]-run[-1][0])+abs(places[i][1]-run[-1][1])>=1.5:run.append(places[i])
            draw()
        if seen[shown]:
            painter.setPen(QPen(QColor("#ffe0a0"),2));painter.setBrush(QColor("#182833"));painter.drawEllipse(QPointF(*pixels[shown]),4,4)

    def _paint_initial_host(self,painter):
        """Where the surfaces and anchors stood before the host began to drift.

        Drawn dashed, in the world, so the gap to the solid scene is the
        host's offset from its initial state.
        """
        if not self.controller.environment["floating_base"]:return
        scene=self.controller.scene
        def initial(point):
            pixel=self.view.project(np.asarray(point,dtype=float))
            return None if pixel is None else QPointF(pixel[0],pixel[1])
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(226,236,242,150),1,Qt.PenStyle.DashLine))
        def trace(points,closed=False):
            pixels=[initial(point) for point in points]
            if any(pixel is None for pixel in pixels):return
            painter.drawPolygon(QPolygonF(pixels)) if closed else painter.drawPolyline(QPolygonF(pixels))
        def box(centre,rotation,half):
            corners=[centre+rotation @ (half*np.array([x,y,z])) for x in (-1,1) for y in (-1,1) for z in (-1,1)]
            for i in range(8):
                for bit in (1,2,4):
                    if not i&bit:trace([corners[i],corners[i|bit]])
        if scene.legacy:solids=scene.obstacles
        else:
            floor=surface_layout(scene)["ground"]
            if floor["visible"]:box(np.asarray(floor["position"]),np.eye(3),np.asarray(floor["size"]))
            solids=resolved_obstacles(scene)
        # Boxes that are there only to be kept clear of are not outlined one by one: one outline goes round the lot.
        unseen=[solid for solid in solids if len(solid.get("color",[1]*4))==4 and solid["color"][3]==0];solids=[solid for solid in solids if solid not in unseen]
        if unseen:
            low=np.min([np.asarray(s["position"])-np.asarray(s["size"]) for s in unseen if s["type"]=="box"],axis=0);high=np.max([np.asarray(s["position"])+np.asarray(s["size"]) for s in unseen if s["type"]=="box"],axis=0)
            box((low+high)/2,np.eye(3),(high-low)/2)
        for solid in solids:
            centre=np.asarray(solid["position"],dtype=float);size=np.asarray(solid["size"],dtype=float)
            rotation=Rotation.from_euler("xyz",solid.get("rotation_deg",[0,0,0]),degrees=True).as_matrix()
            if solid["type"]=="box":box(centre,rotation,size)
            elif solid["type"]=="cylinder":
                # The two end rims, and four lines along the side.
                radius,half=size[0],size[1];angles=np.linspace(0,2*np.pi,37)
                for end in (-half,half):trace([centre+rotation @ np.array([radius*np.cos(t),radius*np.sin(t),end]) for t in angles],closed=True)
                for t in angles[::9][:4]:trace([centre+rotation @ np.array([radius*np.cos(t),radius*np.sin(t),end]) for end in (-half,half)])
        for anchor in scene.anchors:
            was=initial(anchor.pose[:3,3]);now=self.project(anchor.pose[:3,3])
            if was is None or now is None:continue
            painter.drawEllipse(was,5,5);painter.drawLine(was,QPointF(*now))

    def paintGL(self):
        eye=None
        if self.eye is not None and self.eye.isVisible():
            rect=self.eye.image_rect();origin=self.mapFromGlobal(self.eye.mapToGlobal(QPoint(0,0)))
            eye=(self.controller.free_end,(origin.x()+rect.x(),origin.y()+rect.y(),rect.width(),rect.height()))
        self.view.present(self.defaultFramebufferObject(),self.devicePixelRatioF(),eye)
        self.painted_frames+=1
        self.anchor_hits={};self.handles={}
        # Clean view is the scene alone: no labels, handles, arrows or outlines, and nothing to pick.
        if self.clean:return
        painter=QPainter(self);painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.show_initial_host:self._paint_initial_host(painter)
        self._paint_trail(painter);self._paint_intent(painter);self._paint_joint(painter)
        occupied={self.controller.anchor_ids[e] for e,a in self.controller.attached.items() if a}
        for a in self.controller.scene.anchors:
            pixel=self.project(a.pose[:3,3])
            if pixel is None:continue
            self.anchor_hits[a.id]=pixel
            selected=a.id==self.selected_anchor
            painter.setPen(QPen(QColor("#f4c65a" if selected else "#5edbb2" if a.id in occupied else "#7fb4d1"),2))
            painter.setBrush(QColor(12,25,33,180))
            painter.drawEllipse(QPointF(*pixel),9 if selected else 6,9 if selected else 6)
            painter.drawText(QPointF(pixel[0]+11,pixel[1]-9),tr("{name} · 支撑",name=a.name) if a.id in occupied else a.name)
            self._paint_facing(painter,a.pose,painter.pen().color(),.07)
        pose=self.pose();origin=self.project(pose[:3,3])
        if origin is not None:
            colors=["#f27770","#75d591","#72acff"];axes=self.axes(pose)
            painter.setPen(QPen(QColor("#ffe0a0"),2));painter.setBrush(QColor("#182833"));painter.drawEllipse(QPointF(*origin),5,5)
            for i,color in enumerate(colors):
                vector=axes[:,i]*.14
                tip=self.project(pose[:3,3]+vector)
                if tip is None or np.linalg.norm(tip-origin)<7:continue
                painter.setPen(QPen(QColor(color),3));painter.setBrush(QColor(color))
                painter.drawLine(QPointF(*origin),QPointF(*tip))
                painter.drawEllipse(QPointF(*tip),6,6)
                painter.drawText(QPointF(tip[0]+8,tip[1]+5),("↻ " if self.manipulation=="rotate" else "")+"XYZ"[i])
                self.handles[i]=(tip,tip-origin)
            self._paint_facing(painter,pose,QColor("#ffe0a0"),.10)
            if self.manipulation=="rotate" or self.rotation_keys:self._paint_turns(painter,pose[:3,3],colors,axes)
            if not getattr(self,'hud_mode',False):
                hint=tr("左键拖动坐标轴 / 中心点 · 右键转视角 · 滚轮缩放")
                painter.setPen(Qt.PenStyle.NoPen);painter.setBrush(QColor(8,14,18,180))
                painter.drawRoundedRect(QRectF(7,5,min(self.width()-14,painter.fontMetrics().horizontalAdvance(hint)+18),27),4,4)
                painter.setPen(QColor("#e5edf1"));painter.drawText(14,24,hint)
        if self.hud_painter is not None:self.hud_painter(painter)
        painter.end()

    def mousePressEvent(self,event):
        self.setFocus()
        pixel=np.array([event.position().x(),event.position().y()])
        if event.button()==Qt.MouseButton.LeftButton:
            for axis,(tip,vector) in self.handles.items():
                if np.linalg.norm(pixel-tip)<15:
                    self.drag={"pose":self.pose(),"pixel":pixel,"axis":axis,"vector":vector.copy(),"rotation":self.manipulation=="rotate" or bool(event.modifiers()&Qt.KeyboardModifier.ShiftModifier)}
                    return
            origin=self.project(self.pose()[:3,3])
            if origin is not None and np.linalg.norm(pixel-origin)<12:
                self.drag={"pose":self.pose(),"pixel":pixel,"axis":None}
                return
            if self.anchor_hits:
                name=min(self.anchor_hits,key=lambda a:np.linalg.norm(pixel-self.anchor_hits[a]))
                if np.linalg.norm(pixel-self.anchor_hits[name])<18:
                    self.anchor_selected.emit(name);return
        self.last=event.position()

    def mouseMoveEvent(self,event):
        if self.drag is not None:
            pixel=np.array([event.position().x(),event.position().y()])
            delta=pixel-self.drag["pixel"];pose=self.drag["pose"].copy()
            axis=self.drag["axis"]
            if axis is None:
                calibration=self.view.calibration();camera=np.asarray(calibration["camera_optical_to_world"])
                host=self.controller.physics.host_pose()
                depth=self.view.project(host[:3,:3] @ pose[:3,3]+host[:3,3])[2]
                fy=calibration["intrinsics"][1][1]
                pose[:3,3]+=host[:3,:3].T @ camera[:3,:3] @ np.array([delta[0]*depth/fy,delta[1]*depth/fy,0])
            elif self.drag.get("rotation"):
                angle=np.deg2rad((delta[0]-delta[1])*.45)
                # About the axis as it lay when the drag began: the handle does not run away from the hand as the end turns.
                rotation=Rotation.from_rotvec(self.axes(self.drag["pose"])[:,axis]*angle).as_matrix()
                pose[:3,:3]=rotation @ pose[:3,:3]
            else:
                vector=self.drag["vector"]
                distance=float(delta @ vector / max(vector @ vector,1e-6))*.14
                pose[:3,3]+=self.axes(self.drag["pose"])[:,axis]*distance
            self.pose_edited.emit(pose);self.update();return
        if self.last is not None:
            self.observer_manipulated.emit('orbit')
            delta=event.position()-self.last
            self.view.orbit(delta.x()*.35,delta.y()*.25)
            self.last=event.position();self.update()

    def mouseReleaseEvent(self,event):
        self.drag=None;self.last=None

    def wheelEvent(self,event):
        self.observer_manipulated.emit('zoom')
        self.view.request_zoom(event.angleDelta().y())

    def mouseDoubleClickEvent(self,event):
        self.observer_manipulated.emit('reset')
        self.view.request_reset(self.controller.scene.camera)
