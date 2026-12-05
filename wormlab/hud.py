"""Native full-viewport HUD; empty space belongs to the scene, not a widget."""
from __future__ import annotations

import time
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation
from . import __version__,i18n
from .i18n import N_,tr
from .kinematics import rotation_vector
from .qt_runtime import ui_font
from PySide6.QtCore import QCoreApplication,QEvent,QPoint,QPointF,QRect,QRectF,Qt,QTimer,Signal
from PySide6.QtGui import QColor,QFont,QFontMetrics,QPainter,QPen,QPolygonF,QKeySequence,QShortcut
from PySide6.QtWidgets import (QFrame,QHBoxLayout,QVBoxLayout,QWidget,QLabel,
    QPushButton,QTreeWidget,QTreeWidgetItem,QHeaderView,QSizePolicy)


# 'UI-FONT' stands for the interface font, which is known once the application exists.
HUD_STYLE="""
QMainWindow, QWidget#hudDeck { background:#02060c; }
QWidget { background:transparent; color:#d6e5ed; font:13px 'UI-FONT'; }
QFrame#hudPanel { background:rgba(7,17,29,176); border:1px solid rgba(128,180,204,88); }
QWidget#hudHeader { background:rgba(75,123,151,32); border:0; border-bottom:1px solid rgba(125,176,202,65); }
QLabel#hudHeading { color:#b5d2e2; font:12px 'UI-FONT'; letter-spacing:1px; }
QLabel#hudBrand { color:#deedf6; font:600 13px 'UI-FONT'; letter-spacing:2px; }
QLabel#subtitle { color:#93adbd; font-size:12px; }
QLabel#section { color:#bdd5e3; font-size:12px; font-weight:600; padding:3px 0; }
QLabel#metric { color:#ecf6fb; font-size:13px; padding:2px 0; }
QLabel#status { color:#82d9c8; padding:2px 0; }
QLabel#note { color:#95afbd; font-size:12px; }
QDoubleSpinBox,QComboBox,QLineEdit { background:rgba(9,24,38,155); border:1px solid rgba(110,160,190,85); padding:4px 6px; border-radius:0; min-height:20px; selection-background-color:#27617c; }
QDoubleSpinBox:focus,QComboBox:focus { border-color:#8dc9e8; }
QDoubleSpinBox { padding:4px 2px 4px 5px; }
QDoubleSpinBox::up-button { subcontrol-origin:border; subcontrol-position:top right; width:14px; }
QDoubleSpinBox::down-button { subcontrol-origin:border; subcontrol-position:bottom right; width:14px; }
QDoubleSpinBox QLineEdit { background:transparent; border:0; padding:0; min-height:0; }
QDoubleSpinBox:disabled,QComboBox:disabled { color:#587585; border-color:rgba(84,122,146,48); }
QComboBox QAbstractItemView { background:#0c1b2a; color:#d9eaf5; selection-background-color:#244b65; }
QPushButton { background:rgba(22,48,65,125); border:1px solid rgba(108,163,192,100); border-radius:0; padding:5px 8px; min-height:20px; }
QPushButton:hover { background:rgba(50,99,126,165); border-color:#a2d5ed; color:white; }
QPushButton:checked { background:rgba(51,111,143,180); border-color:#96cbe7; }
QPushButton:disabled { background:rgba(12,28,40,65); border-color:rgba(83,118,140,50); color:#5c788a; }
QPushButton#primary { background:rgba(22,83,93,165); border-color:rgba(97,197,205,145); color:#d7ffff; }
QPushButton#primary:hover { background:rgba(30,132,145,210); border-color:#b2ffff; color:#ffffff; }
QPushButton#primary:pressed { background:rgba(13,63,73,220); border-color:#73dce5; color:#d7ffff; }
QPushButton#primary:disabled { background:rgba(12,28,40,65); border-color:rgba(83,118,140,50); color:#5c788a; }
QPushButton#demo { background:rgba(49,91,119,170); border-color:#79b9d9; color:#eefaff; }
QPushButton#demo:hover { background:rgba(66,125,158,210); border-color:#b5e7ff; color:#ffffff; }
QPushButton#demo:pressed { background:rgba(28,63,86,220); border-color:#79b9d9; }
QPushButton#demo:disabled { background:rgba(12,28,40,65); border-color:rgba(83,118,140,50); color:#5c788a; }
QPushButton#danger { background:rgba(115,39,41,190); border-color:#c27b73; color:#ffe1dc; }
QPushButton#danger:hover { background:rgba(162,57,60,225); border-color:#ffaaa1; color:#ffffff; }
QPushButton#danger:pressed { background:rgba(88,27,30,230); border-color:#c27b73; }
QPushButton#danger:disabled { background:rgba(12,28,40,65); border-color:rgba(83,118,140,50); color:#5c788a; }
QPushButton#hudCollapse { background:transparent; border:0; color:#9ebacb; min-height:14px; padding:0 3px; font-size:12px; }
QPushButton#hudRailButton { padding:5px 3px; }
QCheckBox { spacing:6px; padding:0 2px; }
QTabWidget::pane { border:0; background:transparent; }
QTabBar::tab { background:rgba(16,36,52,130); border:0; border-bottom:1px solid rgba(108,166,198,70); padding:7px 9px; color:#a1bbce; }
QTabBar::tab:selected { color:#edfaff; background:rgba(57,105,135,110); border-bottom:2px solid #8ed8f5; }
QScrollArea { background:transparent; border:0; }
QScrollArea > QWidget > QWidget { background:transparent; }
QScrollBar:vertical { background:rgba(5,13,21,90); width:6px; margin:0; }
QScrollBar::handle:vertical { background:rgba(136,184,209,100); min-height:28px; }
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical { height:0; }
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical { background:transparent; }
QListWidget,QTreeWidget,QPlainTextEdit { background:rgba(4,13,23,70); border:0; color:#abc7d8; font-size:12px; selection-background-color:rgba(56,114,148,160); }
QListWidget::item { padding:4px; }
QTreeWidget::item { height:24px; }
QHeaderView::section { background:rgba(31,60,79,100); border:0; border-bottom:1px solid rgba(110,164,193,70); color:#92b2c5; font-size:12px; padding:4px; }
QCheckBox { spacing:5px; padding:2px 0; }
QCheckBox::indicator { width:14px; height:14px; }
QToolTip { background:#132839; color:#e2eff6; border:1px solid #6a99b4; padding:5px; }
"""


class HudText(QLabel):
    """Wrapped HUD text whose height follows its content and available width."""

    def __init__(self,text=''):
        super().__init__(text)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignTop)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Preferred)


def _clear_cutout(widget):
    p=QPainter(widget)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
    p.fillRect(widget.rect(),Qt.GlobalColor.transparent)
    p.end()


class GpuText(HudText):
    """Live HUD label drawn on SceneCanvas's GPU pass through a clear cutout.

    Keeps the real QLabel in the layout so text(), sizeHint(), tooltips and layout
    checks stay accurate, while steady-state text updates skip dirtying Qt's 4K
    software backing store.
    """

    def __init__(self,text='',*,color='#ecf6fb',pixel_size=13,bg=None,wrap=True,pad_y=0,align=None):
        super().__init__(text)
        self._gpu_text=str(text)
        self._gpu_color=QColor(color)
        self._gpu_pixel_size=int(pixel_size)
        self._gpu_bg=QColor(*bg) if bg is not None else None
        self._gpu_pad_y=int(pad_y)
        self._gpu_align=align if align is not None else (Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignTop)
        self._gpu_font=None
        self._gpu_fm=None
        self._gpu_active=False
        if not wrap:
            self.setWordWrap(False)
            self.setAlignment(self._gpu_align)

    def _font(self):
        if self._gpu_font is None:
            font=QFont(ui_font());font.setPixelSize(self._gpu_pixel_size)
            self._gpu_font=font;self._gpu_fm=QFontMetrics(font)
        return self._gpu_font

    def text(self):
        return self._gpu_text

    def setText(self,text):
        text=str(text)
        if text==self._gpu_text:return
        old=self._gpu_text;self._gpu_text=text
        if not self._gpu_active:
            super().setText(text);return
        if not self.wordWrap():return
        win=self.window()
        if win is not None and win.isVisible() and not self.isVisible():return
        if text.count('\n')!=old.count('\n'):
            super().setText(text);return
        self._font();width=max(self.width(),1)
        flags=int(self._gpu_align|Qt.TextFlag.TextWordWrap)
        if self._gpu_fm.boundingRect(QRect(0,0,width,10000),flags,text).height()!=self._gpu_fm.boundingRect(QRect(0,0,width,10000),flags,old).height():
            super().setText(text)

    def showEvent(self,event):
        super().showEvent(event)
        if self._gpu_active and self.wordWrap() and QLabel.text(self)!=self._gpu_text:
            super().setText(self._gpu_text)

    def paintEvent(self,event):
        if self._gpu_active:_clear_cutout(self);return
        super().paintEvent(event)

    def draw_gpu(self,p):
        rect=self.rect()
        if self._gpu_bg is not None:p.fillRect(rect.adjusted(-2,-2,2,2),self._gpu_bg)
        p.setFont(self._font());p.setPen(self._gpu_color)
        flags=self._gpu_align|(Qt.TextFlag.TextWordWrap if self.wordWrap() else Qt.TextFlag(0))
        p.drawText(rect.adjusted(0,self._gpu_pad_y,0,-self._gpu_pad_y),flags,self._gpu_text)


class AnchorTable(QTreeWidget):
    """Anchor overview list whose viewport rows are GPU-drawn to avoid 4K backing-store stalls."""

    def __init__(self,parent=None):
        super().__init__(parent)
        self._gpu_active=False;self._anchor_ids=[];self._gpu_rows=[];self._font=None;self._on_dirty=None

    def viewportEvent(self,event):
        if self._gpu_active and event.type()==QEvent.Type.Paint:
            _clear_cutout(self.viewport());return True
        return super().viewportEvent(event)

    def scrollContentsBy(self,dx,dy):
        super().scrollContentsBy(dx,dy)
        if self._gpu_active and self._on_dirty is not None:self._on_dirty()

    def sync_rows(self,rows):
        ids=[row[0] for row in rows];rebuilt=False
        if ids!=self._anchor_ids:
            self._anchor_ids=ids;rebuilt=True;self.clear()
            for aid,name,*_ in rows:
                item=QTreeWidgetItem([name,'','']);item.setData(0,Qt.ItemDataRole.UserRole,aid);self.addTopLevelItem(item)
        self._gpu_rows=rows
        return rebuilt

    def draw_gpu(self,p):
        vp=self.viewport();rect_vp=vp.rect();pad=rect_vp.adjusted(-2,-2,2,2)
        p.fillRect(pad,QColor(7,17,29,176));p.fillRect(pad,QColor(4,13,23,70))
        if self._font is None:
            font=QFont(ui_font());font.setPixelSize(12);self._font=font
        p.setFont(self._font);fm=p.fontMetrics();header=self.header()
        x0,w0=header.sectionViewportPosition(0),header.sectionSize(0)
        x1,w1=header.sectionViewportPosition(1),header.sectionSize(1)
        x2,w2=header.sectionViewportPosition(2),header.sectionSize(2)
        align=Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter
        base_pen=QColor('#abc7d8')
        for i,(_,name,dist,status,colour,selected) in enumerate(self._gpu_rows):
            item=self.topLevelItem(i)
            if item is None:continue
            row_rect=self.visualItemRect(item)
            if not row_rect.isValid() or row_rect.bottom()<0 or row_rect.top()>rect_vp.height():continue
            if selected:p.fillRect(QRect(0,row_rect.top(),rect_vp.width(),row_rect.height()),QColor(56,114,148,160))
            p.setPen(base_pen)
            p.drawText(QRect(x0+4,row_rect.top(),max(0,w0-8),row_rect.height()),align,fm.elidedText(name,Qt.TextElideMode.ElideRight,max(0,w0-8)))
            p.drawText(QRect(x1+4,row_rect.top(),max(0,w1-8),row_rect.height()),align,dist)
            p.setPen(QColor(colour))
            p.drawText(QRect(x2+4,row_rect.top(),max(0,w2-8),row_rect.height()),align,status)


class HudPanel(QFrame):
    collapsed_changed=Signal()

    def __init__(self,title,parent):
        super().__init__(parent);self.setObjectName('hudPanel');self.collapsed=False
        layout=QVBoxLayout(self);layout.setContentsMargins(0,0,0,0);layout.setSpacing(0)
        header=QWidget();header.setObjectName('hudHeader');row=QHBoxLayout(header);row.setContentsMargins(10,4,7,4)
        self.heading=QLabel(title);self.heading.setObjectName('hudHeading');row.addWidget(self.heading,1)
        self.collapse=QPushButton(tr('收起'));self.collapse.setObjectName('hudCollapse');self.collapse.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.collapse.clicked.connect(self.toggle);row.addWidget(self.collapse);layout.addWidget(header)
        self.body=QWidget();self.content=QVBoxLayout(self.body);self.content.setContentsMargins(10,8,10,8);self.content.setSpacing(6);layout.addWidget(self.body,1)
        self.header_height=32

    def toggle(self):
        self.collapsed=not self.collapsed;self.body.setVisible(not self.collapsed)
        self.collapse.setText(tr('展开') if self.collapsed else tr('收起'));self.collapsed_changed.emit()

    def place(self,x,y,w,h):
        self.setGeometry(int(x),int(y),int(w),self.header_height if self.collapsed else int(h))


def advanced(readout):
    """Whether simulated time has moved on since this readout last sampled its traces.

    Traces are histories of the simulation, so they stand still while it is
    paused. Returns None when time went back: a reset or a new scene.
    """
    now=float(readout.workbench.controller.physics.data.time);before=getattr(readout,'_sampled_at',None);readout._sampled_at=now
    if before is not None and now<before:return None
    return before is None or now>before


def draw_trace(p,trace,left,right,base,height,colour):
    """Recent magnitudes as a line that enters from the right, scaled to their own peak."""
    if len(trace)<2 or right-left<=24:return
    top=max(max(trace),1e-9);count=trace.maxlen-1
    p.setPen(QPen(colour,1));p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPolyline([QPointF(left+(right-left)*(count-len(trace)+1+i)/count,base-height*value/top) for i,value in enumerate(trace)])


class JointReadout(QWidget):
    """Seven finite joint indicators and real support/camera state."""
    # The joint rows sit this far down, below the momentum totals.
    LOWER=16

    def record(self):
        if not advanced(self):return
        motion=self.workbench.controller.motion
        self._traces[0].append(float(np.linalg.norm(motion.angular)));self._traces[1].append(float(np.linalg.norm(motion.linear)))

    def __init__(self,w,parent):
        super().__init__(parent);self.workbench=w
        self.setMouseTracking(True);self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._drag=None;self._hover=None;self._end=None;self._gpu_active=False
        self._font_8=QFont(ui_font(),8);self._font_9=QFont(ui_font(),9);self._font_12=QFont(ui_font(),12)
        # Recent momentum magnitudes, one sample per HUD refresh, for the traces.
        self._traces=(deque(maxlen=120),deque(maxlen=120))
        self.setToolTip(tr('关节条：手动操控时左右拖动以调整关节角，按住 Alt 微调；鼠标悬停时画面标出对应关节。路线运行、规划、保持与支撑交接期间不可拖动。\n两端方框：显示锁紧状态；夹紧、承载确认与松开期间显示阶段、锁紧扭矩与行程进度。点击活动端方框，将其锁紧于所在锚点并交接支撑。\n第二排为本段运动：各关节已转过的角度（刻线为规划值），左侧为七轴转角合计，右侧为机械臂扫掠距离，斜线后为规划值。\n上排角动量为机械臂绕支撑锚点的角动量，线动量为机械臂质心动量，均为世界系下的模；斜线前为当前值，斜线后为本段峰值；其下为累计交换量，分本段与复位以来两项；右侧曲线为近十秒的模。所在物体承受等量反向的动量。\n最下排为各电机当前输出扭矩，条长为其占扭矩上限的比例。'))

    def _repaint(self):
        if self._gpu_active:self.workbench.canvas.update()
        else:self.update()

    def joint_rect(self,index):
        cell=(self.width()-144)/7
        return QRectF(72+index*cell,54+self.LOWER,cell,58)

    def joint_at(self,position):
        return next((i for i in range(7) if self.joint_rect(i).contains(position)),None)

    def end_rect(self,end):
        return QRectF(8 if end=='A' else self.width()-64,56+self.LOWER,56,52)

    def end_at(self,position):
        return next((end for end in 'AB' if self.end_rect(end).contains(position)),None)

    def end_status(self,end):
        """An end's lock in three parts: what it is doing, a line under that, and how far its ring has turned towards clamped (None while it is at rest).

        The lock is not on a timer. Its ring is turned by a motor until the torque it meets says it has
        bitten, and the support is handed over only once the holding torque has stayed in its window:
        so while it works, the travel and the torque are what there is to watch.
        """
        c=self.workbench.controller;lock=c.backend.clamps[end];axis=c.config.anchor_axes[end]
        span=abs(float(axis['clamp_deg'])-float(axis['release_deg']));share=float(np.clip(np.rad2deg(lock['travel_rad'])/span,0,1)) if span else 0.
        busy={'clamping':N_('夹紧中'),'releasing':N_('松开中'),'failed':N_('夹紧失败'),'stopped':N_('锁紧中止')}.get(lock['state'])
        if busy is None and c.transfer==end and c.transfer_stage=='confirming':busy=N_('承载确认')
        if busy:return tr(busy),f"{lock['torque_nm']:.1f} N·m",share
        if c.attached[end]:
            anchor=c.anchor_ids[end]
            return tr('已锚定'),c.scene.anchor(anchor).name if anchor is not None else tr('待确认'),None
        return tr('未锚定'),tr('握牌') if c.prop_held==end else tr('自由'),None

    def mousePressEvent(self,event):
        end=self.end_at(event.position())
        if event.button()==Qt.MouseButton.LeftButton and end is not None:
            self.workbench.switch_support(end);self._repaint();event.accept();return
        index=self.joint_at(event.position())
        if event.button()==Qt.MouseButton.LeftButton and index is not None and self.workbench.manual_joints_available():
            c=self.workbench.controller
            goal=c._jog_goal if c.phase=='JOGGING' and c._jog_goal is not None else c.physics.desired
            self._drag={'index':index,'x':event.position().x(),'angle':float(np.rad2deg(goal[index]))}
            self.setFocus();self._repaint();event.accept();return
        super().mousePressEvent(event)

    def mouseMoveEvent(self,event):
        if self._drag is not None and not event.buttons()&Qt.MouseButton.LeftButton:self._drag=None
        available=self.workbench.manual_joints_available()
        # The joint under the pointer is marked on the arm whether or not it can be turned just now.
        self._hover=self.joint_at(event.position());self._end=self.end_at(event.position());self._mark()
        self.setCursor(Qt.CursorShape.PointingHandCursor if self._end is not None else Qt.CursorShape.SizeHorCursor if available and self._hover is not None or self._drag is not None else Qt.CursorShape.ArrowCursor)
        if self._drag is not None:
            if not available:self._drag=None
            else:
                index=self._drag['index'];scale=.1 if event.modifiers()&Qt.KeyboardModifier.AltModifier else .5
                angle=self._drag['angle']+(event.position().x()-self._drag['x'])*scale
                lo,hi=np.rad2deg(self.workbench.controller.config.limits[index])
                angle=float(np.clip(angle,lo,hi));self._drag['x']=event.position().x()
                if self.workbench.set_joint_angle(index,angle):self._drag['angle']=angle
        self._repaint();event.accept()

    def mouseReleaseEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton:self._drag=None;self._repaint()
        super().mouseReleaseEvent(event)

    def leaveEvent(self,event):
        self._hover=None;self._end=None;self._mark();self._repaint();super().leaveEvent(event)

    def _mark(self):
        """Have the view mark the joint the pointer is over, or the one being dragged."""
        canvas=self.workbench.canvas;joint=self._drag['index'] if self._drag is not None else self._hover
        if canvas.joint!=joint:
            canvas.joint=joint;canvas.update()

    def paintEvent(self,event):
        if self._gpu_active:_clear_cutout(self);return
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing);self.draw_gpu(p);p.end()

    def draw_gpu(self,p):
        p.save()
        w=self.workbench;c=w.controller
        p.setPen(QPen(QColor(137,195,222,95),1));p.setBrush(QColor(6,17,28,160));p.drawRect(self.rect().adjusted(0,0,-1,-1))
        p.setFont(self._font_9);p.setPen(QColor('#8fafc3'))
        # Momentum of the arm right now and the largest so far in this move:
        # what the body it stands on has to take up, with the opposite sign.
        motion=c.motion;width=self.width()
        angular=f'{np.linalg.norm(motion.angular):.2f}/{motion.peak_angular:.2f}';linear=f'{np.linalg.norm(motion.linear):.2f}/{motion.peak_linear:.2f}'
        columns=((.024,.12,tr('支撑端'),c.support,False),(.15,.12,tr('活动端'),c.free_end,False),(.28,.20,tr('观察距离'),f'{w.view.camera.distance:.2f} m',False),
                 (.49,.26,tr('角动量 N·m·s'),angular,True),(.76,.24,tr('线动量 kg·m/s'),linear,True))
        # A translated heading longer than its column is cut short rather than run into the next one.
        translated=i18n.current()!=i18n.SOURCE
        for x,span,label,value,momentum in columns:
            p.drawText(QRectF(x*width,7,span*width,18),Qt.AlignmentFlag.AlignLeft,p.fontMetrics().elidedText(label,Qt.TextElideMode.ElideRight,int(span*width)-4) if translated else label)
            p.setFont(self._font_12);p.setPen(QColor('#e8bc79' if momentum else '#dfedf5'));p.drawText(QRectF(x*width,26,span*width,22),Qt.AlignmentFlag.AlignLeft,str(value))
            p.setFont(self._font_9);p.setPen(QColor('#8fafc3'))
        # Momentum handed back and forth: over this move, and since the scene
        # was reset. Beside it, the last ten seconds of the magnitude.
        totals=((.49,.26,motion.angular_exchange,motion.total_angular_exchange,self._traces[0]),(.76,.24,motion.linear_exchange,motion.total_linear_exchange,self._traces[1]))
        p.setFont(self._font_8)
        for x,span,move,total,trace in totals:
            p.setPen(QColor('#8fafc3'));p.drawText(QRectF(x*width,49,span*width,15),Qt.AlignmentFlag.AlignLeft,tr('单步 {move:.2f} · 累计 {total:.1f}',move=move,total=total))
            left=x*width+p.fontMetrics().horizontalAdvance('0.00/0.00')*1.5+10;right=(x+span)*width-8
            draw_trace(p,trace,left,right,45,17,QColor(232,188,121,170))
        p.setFont(self._font_9);p.setPen(QColor('#8fafc3'))
        p.translate(0,self.LOWER)
        available=w.manual_joints_available()
        if not available:self._drag=None
        for end,x in (('A',8),('B',self.width()-64)):
            state,anchor,share=self.end_status(end);locked=c.attached[end]
            color=QColor('#73d9b6' if end=='A' else '#83c8ff')
            p.setPen(QPen(color if locked or self._end==end else QColor('#527184'),2 if self._end==end else 1));p.setBrush(QColor(28,70,82,170) if self._end==end else QColor(12,39,46,150) if locked else QColor(7,20,31,140))
            p.drawRect(QRectF(x,56,56,52))
            if share is not None:
                # The lock at work: how far its ring has turned towards clamped.
                p.fillRect(QRectF(x+3,104,50,2),QColor(85,120,144,150));p.fillRect(QRectF(x+3,104,50*share,2),QColor('#e8bc79'))
            p.setFont(self._font_9);p.setPen(color);p.drawText(QRectF(x,57,56,16),Qt.AlignmentFlag.AlignCenter,tr('{end} 端',end=end))
            p.setFont(self._font_8);p.setPen(QColor('#cdeee3') if locked else QColor('#7894a5'))
            if share is not None:p.setPen(QColor('#e8bc79'))
            p.drawText(QRectF(x-2,73,60,15),Qt.AlignmentFlag.AlignCenter,state)
            p.setPen(QColor('#e8bc79') if share is not None else QColor('#90afbf'));text=p.fontMetrics().elidedText(anchor,Qt.TextElideMode.ElideRight,50)
            p.drawText(QRectF(x+3,88,50,15),Qt.AlignmentFlag.AlignCenter,text)
        p.setFont(self._font_8)
        for i,angle in enumerate(np.rad2deg(c.physics.q)):
            rect=self.joint_rect(i).translated(0,-self.LOWER);x=rect.x();cell=rect.width();lo,hi=np.rad2deg(c.config.limits[i])
            # A joint that turns without end shows where it is within the turn, and has no end to warn of.
            endless=bool(c.config.continuous[i]);ratio=((angle+180)%360)/360 if endless else float(np.clip((angle-lo)/(hi-lo),0,1))
            color=QColor('#edb47b' if abs(angle)>170 and not endless else '#83d3e9' if available else '#688596')
            if self._hover==i or self._drag is not None and self._drag['index']==i:
                p.fillRect(rect.adjusted(1,0,-1,-2),QColor(69,135,158,65 if available else 30))
            p.setPen(QColor('#bcdbea' if available else '#7893a2'));p.drawText(QRectF(x,55,cell,18),Qt.AlignmentFlag.AlignCenter,f'J{i+1}')
            p.setPen(color);p.drawText(QRectF(x,74,cell,19),Qt.AlignmentFlag.AlignCenter,f'{angle:.0f}°')
            start=x+3;length=cell-6
            p.setPen(QPen(QColor(85,120,144,120),3));p.drawLine(int(start),101,int(start+length),101)
            if c.phase=='JOGGING' and c._jog_goal is not None:
                goal=float(np.rad2deg(c._jog_goal[i]));mark=start+(((goal+180)%360)/360 if endless else float(np.clip((goal-lo)/(hi-lo),0,1)))*length
                p.setPen(Qt.PenStyle.NoPen);p.setBrush(QColor('#e8bc79'));p.drawEllipse(QRectF(mark-2,99,4,4))
            p.setPen(QPen(color,3));mark=start+ratio*length;p.drawLine(int(mark),97,int(mark),105)
        # This move: how far each joint has turned and how far the arm has swept,
        # measured from the simulation, against what the planner expected.
        turned=np.rad2deg(motion.rotation);planned=motion.planned
        expected=None if planned is None else np.rad2deg(planned['rotation_rad'])
        scale=max(1.,float(turned.max()),0. if expected is None else float(expected.max()))
        for i in range(7):
            rect=self.joint_rect(i).translated(0,-self.LOWER);start=rect.x()+3;length=rect.width()-6
            p.setPen(QPen(QColor(85,120,144,120),3));p.drawLine(int(start),121,int(start+length),121)
            p.setPen(QPen(QColor('#e8bc79'),3));p.drawLine(int(start),121,int(start+length*min(1.,turned[i]/scale)),121)
            if expected is not None:
                mark=start+length*min(1.,expected[i]/scale);p.setPen(QPen(QColor('#dfedf5'),1));p.drawLine(int(mark),117,int(mark),125)
            p.setPen(QColor('#e8bc79') if turned[i]>=.5 else QColor('#688596'));p.drawText(QRectF(rect.x(),127,rect.width(),17),Qt.AlignmentFlag.AlignCenter,f'{turned[i]:.0f}°')
        total=float(turned.sum())
        rotation=f'{total:.0f}°' if expected is None else f'{total:.0f}/{float(expected.sum()):.0f}°'
        sweep=f'{motion.sweep:.2f}m' if planned is None else f"{motion.sweep:.2f}/{planned['sweep_m']:.2f}m"
        for x,label,value in ((8,tr('转角'),rotation),(self.width()-64,tr('扫掠'),sweep)):
            p.setPen(QColor('#8fafc3'));p.drawText(QRectF(x,113,56,15),Qt.AlignmentFlag.AlignCenter,label)
            p.setPen(QColor('#e8bc79'));p.drawText(QRectF(x-4,128,64,16),Qt.AlignmentFlag.AlignCenter,value)
        # What each motor is putting out right now, against its torque limit.
        torque=np.asarray(c.physics.data.actuator_force[:7],dtype=float);limit=float(c.config["torque_limit_nm"])
        for i in range(7):
            rect=self.joint_rect(i).translated(0,-self.LOWER);start=rect.x()+3;length=rect.width()-6;share=min(1.,abs(torque[i])/limit)
            colour=QColor('#e58b7c' if share>.8 else '#9fd3a6')
            p.setPen(QPen(QColor(85,120,144,120),3));p.drawLine(int(start),153,int(start+length),153)
            p.setPen(QPen(colour,3));p.drawLine(int(start),153,int(start+length*share),153)
            p.setPen(colour if abs(torque[i])>=.05 else QColor('#688596'));p.drawText(QRectF(rect.x(),159,rect.width(),17),Qt.AlignmentFlag.AlignCenter,f'{torque[i]:+.1f}')
        for x,label,value in ((8,tr('扭矩 N·m'),tr('限 {limit:.0f}',limit=limit)),(self.width()-64,tr('最大'),f'{np.abs(torque).max():.1f}')):
            p.setPen(QColor('#8fafc3'));p.drawText(QRectF(x-4,145,64,15),Qt.AlignmentFlag.AlignCenter,label)
            p.setPen(QColor('#9fd3a6'));p.drawText(QRectF(x-4,160,64,16),Qt.AlignmentFlag.AlignCenter,value)
        p.restore()


def round_span(value,least):
    """The next round figure (1, 2 or 5 times a power of ten) at or above a value."""
    value=max(float(value),least);decade=10**np.floor(np.log10(value))
    return float(next(decade*k for k in (1,2,5,10) if decade*k>=value*(1-1e-9)))


class HostReadout(QWidget):
    """How the body the robot stands on has moved from where it started.

    Left column, its attitude; right column, its position. On top, the turn
    and the offset from the start, each inside a sphere drawn as the overview
    camera sees it, so that a tilt to the left here is a tilt to the left in
    the scene; each sphere names its full scale in its corner. Below, the
    angular velocity and the velocity: now against the peak, and the recent trace.
    """
    WIDTH=264
    HEIGHT=200
    RADIUS=30
    GLOBES=61
    RATES=127
    GAINS=(1,2,5,10,20,50,100,200,500)
    AXES=('#f27770','#75d591','#72acff')
    TURN='#e8bc79'
    SHIFT='#83d3e9'

    def __init__(self,w,parent):
        super().__init__(parent);self.workbench=w;self._trail=deque(maxlen=240);self._gpu_active=False;self._fonts=None
        t=np.linspace(0,2*np.pi,49)
        self._circles=tuple(np.outer(np.cos(t),np.eye(3)[(a+1)%3])+np.outer(np.sin(t),np.eye(3)[(a+2)%3]) for a in range(3))
        # Recent angular and linear speed, and the highest of each since the scene was reset.
        self._traces=(deque(maxlen=120),deque(maxlen=120));self._peaks=[0.,0.]
        self.setToolTip(tr('所在物体相对初始状态的变化。\n'
                        '左上 转角：按总览当前视角绘制，虚线为初始方向，实线为当前方向；转到球面即为右上角标出的量程。\n'
                        '右上 位移：球心为初始位置，圆点为当前位置，细线为走过的轨迹，点线是它在 XY 平面上的落点。\n'
                        '下排 角速度、速度：斜线前为当前值，斜线后为复位以来的峰值，下方为最近一段的曲线和 X、Y、Z 分量；暂停时曲线停住。'))

    def _ensure_fonts(self):
        if self._fonts is None:
            def px(size):f=QFont(ui_font());f.setPixelSize(size);return f
            self._fonts=(px(10),px(11),px(15),px(12))
        return self._fonts

    def record(self):
        moved=advanced(self)
        if moved is None:
            # A reset or a new scene starts the host from its initial pose again.
            self._trail.clear();self._peaks=[0.,0.]
            for trace in self._traces:trace.clear()
        if not moved:return
        physics=self.workbench.controller.physics;state=physics.host_state();self._trail.append(physics.host_pose()[:3,3].copy())
        rates=(float(np.rad2deg(np.linalg.norm(state['angular_velocity_rad_s']))),float(np.linalg.norm(state['linear_velocity_m_s']))*1000)
        for i,rate in enumerate(rates):
            self._traces[i].append(rate);self._peaks[i]=max(self._peaks[i],rate)

    def _globe(self,p,centre,cam2):
        """A sphere of the plot's radius: its outline, its three great circles and the ends of the axes."""
        radius=self.RADIUS
        p.setPen(QPen(QColor(137,195,222,120),1));p.setBrush(QColor(60,110,140,26));p.drawEllipse(QPointF(*centre),radius,radius)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for axis,circle in enumerate(self._circles):
            p.setPen(QPen(QColor(137,195,222,95 if axis==2 else 45),1))
            pts=centre+(circle @ cam2)*radius
            p.drawPolyline([QPointF(pt[0],pt[1]) for pt in pts.tolist()])
        ends=centre+cam2*radius
        for axis,colour in enumerate(self.AXES):
            end=ends[axis]
            p.setPen(QPen(QColor(colour),1));p.drawLine(QPointF(*(centre+(end-centre)*.86)),QPointF(*end))

    def _vector(self,p,centre,cam2,vector,colour):
        """A point inside the globe, with its foot on the XY plane so that its depth can be read."""
        radius=self.RADIUS;tip=centre+(vector @ cam2)*radius;foot=centre+(np.array([vector[0],vector[1],0.]) @ cam2)*radius
        p.setPen(QPen(QColor(226,236,242,105),1,Qt.PenStyle.DotLine));p.drawLine(QPointF(*centre),QPointF(*foot));p.drawLine(QPointF(*foot),QPointF(*tip))
        p.setPen(QPen(QColor(colour),1.6));p.drawLine(QPointF(*centre),QPointF(*tip))
        p.setPen(Qt.PenStyle.NoPen);p.setBrush(QColor(colour));p.drawEllipse(QPointF(*tip),3.2,3.2)

    def paintEvent(self,event):
        if self._gpu_active:_clear_cutout(self);return
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing);self.draw_gpu(p);p.end()

    def draw_gpu(self,p):
        w=self.workbench;physics=w.controller.physics
        p.setPen(QPen(QColor(128,180,204,88),1));p.setBrush(QColor(7,17,29,176));p.drawRect(self.rect().adjusted(0,0,-1,-1))
        p.setPen(Qt.PenStyle.NoPen);p.setBrush(QColor(75,123,151,32));p.drawRect(QRectF(1,1,self.width()-2,22))
        p.setPen(QPen(QColor(125,176,202,65),1));p.drawLine(QPointF(1,23),QPointF(self.width()-1,23))
        pose=physics.host_pose();state=physics.host_state()
        moved=pose[:3,3]*1000;turn=rotation_vector(pose[:3,:3]);turned=np.rad2deg(turn);angle=float(np.linalg.norm(turned))
        speed=np.asarray(state['linear_velocity_m_s'])*1000;spin=np.rad2deg(state['angular_velocity_rad_s'])
        # World directions as the overview camera sees them: right and down on screen.
        camera=w.view._camera_projection()[0][:3,:3] if w.view.ready else np.eye(3)
        cam2=camera[:,:2]
        small,value,large,title=self._ensure_fonts()
        p.setFont(title);p.setPen(QColor('#b5d2e2'));p.drawText(QRectF(10,3,self.width()-20,18),Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter,tr('所在物体偏移'))
        half=self.width()/2;radius=self.RADIUS
        def figure(column,top,colour,text):
            p.setFont(value);p.setPen(QColor(colour));p.drawText(QRectF(column*half,top,half,14),Qt.AlignmentFlag.AlignCenter,text)
        def name(column,top,text):
            p.setFont(small);p.setPen(QColor('#7f9cae'));p.drawText(QRectF(column*half+8,top,60,12),Qt.AlignmentFlag.AlignLeft,text)
        def scale(column,top,text):
            # What the sphere's radius stands for, in its corner apart from the reading.
            p.setFont(small);p.setPen(QColor('#7f9cae'));p.drawText(QRectF(column*half+8,top,half-16,12),Qt.AlignmentFlag.AlignRight,text)
        def parts(column,top,texts):
            # The three world components, each in the colour of its axis.
            p.setFont(small);third=(half-16)/3
            for axis,text in enumerate(texts):
                p.setPen(QColor(self.AXES[axis]).lighter(125));p.drawText(QRectF(column*half+8+axis*third,top,third,12),Qt.AlignmentFlag.AlignCenter,text)
        def rate(column,label,colour,now,digits,vector):
            # The same form as the arm's momentum: now against the peak, then the recent trace.
            left=column*half+10;top=self.RATES
            p.setFont(small);p.setPen(QColor('#8fafc3'));p.drawText(QRectF(left,top,half-20,12),Qt.AlignmentFlag.AlignLeft,label)
            p.setFont(large);p.setPen(QColor(colour));p.drawText(QRectF(left,top+13,half-20,18),Qt.AlignmentFlag.AlignLeft,f'{now:.{digits}f}/{max(now,self._peaks[column]):.{digits}f}')
            tint=QColor(colour);tint.setAlpha(170);draw_trace(p,self._traces[column],left,(column+1)*half-10,top+52,18,tint)
            parts(column,top+57,[f'{part:+.{digits}f}' for part in vector])
        p.setPen(QPen(QColor(125,176,202,45),1));p.drawLine(QPointF(half,30),QPointF(half,self.height()-7))
        below=self.GLOBES+radius
        # Turn from the start. A small turn is drawn larger by a round factor;
        # an axis reaching the sphere has turned by the full scale, 90° over that factor.
        gain=next((g for g in reversed(self.GAINS) if angle*g<=30),1)
        shown=Rotation.from_rotvec(turn*gain).as_matrix() if angle>1e-9 else np.eye(3);centre=np.array([half*.5,self.GLOBES]);self._globe(p,centre,cam2)
        was_pts=centre+cam2*radius;now_pts=centre+(shown.T @ cam2)*radius
        for axis,colour in enumerate(self.AXES):
            start=QPointF(*centre)
            p.setPen(QPen(QColor(226,236,242,120),1,Qt.PenStyle.DashLine));p.drawLine(start,QPointF(*was_pts[axis]))
            p.setPen(QPen(QColor(colour),2));p.drawLine(start,QPointF(*now_pts[axis]))
        name(0,self.GLOBES-radius-1,tr('转角'));scale(0,self.GLOBES-radius-1,f'{90/gain:g}°');figure(0,below+3,self.TURN,f'{angle:.2f}°');parts(0,below+16,[f'{part:+.2f}' for part in turned])
        # Offset: the dot inside a sphere whose radius is the full scale.
        trail_arr=np.asarray(self._trail) if self._trail else None
        far=max(float(np.linalg.norm(pose[:3,3])),float(np.linalg.norm(trail_arr,axis=1).max()) if trail_arr is not None else 0.)*1000
        span=round_span(far,.1);centre=np.array([half*1.5,self.GLOBES]);self._globe(p,centre,cam2)
        if trail_arr is not None and len(trail_arr)>1:
            pts=centre+(trail_arr @ cam2)*(1000/span*radius)
            p.setPen(QPen(QColor(131,211,233,120),1));p.drawPolyline([QPointF(pt[0],pt[1]) for pt in pts.tolist()])
        self._vector(p,centre,cam2,moved/span,self.SHIFT)
        name(1,self.GLOBES-radius-1,tr('位移'));scale(1,self.GLOBES-radius-1,f'{span:g} mm');figure(1,below+3,self.SHIFT,f'{np.linalg.norm(moved):.1f} mm');parts(1,below+16,[f'{part:+.1f}' for part in moved])
        # The two rates.
        p.setPen(QPen(QColor(125,176,202,45),1));p.drawLine(QPointF(8,self.RATES-4),QPointF(self.width()-8,self.RATES-4))
        rate(0,tr('角速度 °/s'),self.TURN,float(np.linalg.norm(spin)),3,spin);rate(1,tr('速度 mm/s'),self.SHIFT,float(np.linalg.norm(speed)),2,speed)


class HistoryBar(QWidget):
    """Look back over the simulation while it is paused.

    A slim strip that is there only while there is something to look back at.
    Dragging shows a past instant in every panel and in the scene; the play button
    on the right plays the history forward from there to the present. Nothing is
    simulated and nothing of the present is lost. The right-hand end is now.
    """
    HEIGHT=24;WIDTH=640;LABEL=56

    def __init__(self,w,parent):
        super().__init__(parent);self.workbench=w;self._hover=False;self._drag=False;self._gpu_active=False;self._font=None
        self.setCursor(Qt.CursorShape.PointingHandCursor);self.hide()
        self.setToolTip(tr('拖动、滚轮或左右方向键：查看过去 900 秒仿真时间内任一时刻的画面和全部状态，每 0.1 秒一个时刻。\n按住 ← / → 快退 / 快进，按得越久越快。\n右侧播放键：从所看时刻按快放倍率回放到当前。最右的键：直接回到当前。\n只是查看：继续、步进或停止都从当前状态接着走。总览里的黄线是活动端走过的轨迹。'))

    def _repaint(self):
        if self._gpu_active:self.workbench.canvas.update()
        else:self.update()

    def _track(self):
        return 14,self.width()-2*self.HEIGHT-self.LABEL-12

    def _seek(self,x):
        first,last=self._track()
        self.workbench.seek(round(float(np.clip((x-first)/max(last-first,1),0,1))*(len(self.workbench._history)-1)))

    def mousePressEvent(self,event):
        if event.button()!=Qt.MouseButton.LeftButton:return
        x=event.position().x()
        if x>self.width()-self.HEIGHT:self.workbench.leave_review()
        elif x>self.width()-2*self.HEIGHT:self.workbench.toggle_replay()
        else:self._drag=True;self._seek(x)
        self._repaint()

    def mouseMoveEvent(self,event):
        if self._drag:self._seek(event.position().x())

    def mouseReleaseEvent(self,event):
        self._drag=False;self._repaint()

    def wheelEvent(self,event):
        # One instant at a time, finer than a pixel of the track.
        if event.angleDelta().y():self.workbench.seek(max(self.workbench.shown_instant+(1 if event.angleDelta().y()>0 else -1),0))
        event.accept()

    def enterEvent(self,event):
        self._hover=True;self._repaint()

    def leaveEvent(self,event):
        self._hover=False;self._repaint()

    def sync(self):
        w=self.workbench
        want=bool(self.parent().hud_visible and w.paused and len(w._history)>1)
        if want!=self.isVisibleTo(self.parent()):self.setVisible(want)
        if want and not self._gpu_active:self.update()

    def paintEvent(self,event):
        if self._gpu_active:_clear_cutout(self);return
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing);self.draw_gpu(p);p.end()

    def draw_gpu(self,p):
        w=self.workbench;count=len(w._history);reviewing=w.reviewing;mid=self.height()/2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(7,17,29,150));p.drawRoundedRect(QRectF(self.rect()),mid,mid)
        amber=QColor('#e8bc79');button=amber if reviewing else QColor(92,120,138)
        # Play from the instant shown, or hold the playback.
        x=self.width()-self.HEIGHT-mid+2;p.setBrush(button)
        if w.replaying:p.drawRect(QRectF(x-4,mid-4.5,3,9));p.drawRect(QRectF(x+1,mid-4.5,3,9))
        else:p.drawPolygon(QPolygonF([QPointF(x-3,mid-5),QPointF(x-3,mid+5),QPointF(x+5,mid)]))
        first,last=self._track();at=first+(last-first)*self.workbench.shown_instant/max(count-1,1);active=self._hover or self._drag;thick=4 if active else 2
        p.setBrush(QColor(137,195,222,70));p.drawRoundedRect(QRectF(first,mid-thick/2,last-first,thick),thick/2,thick/2)
        p.setBrush(QColor(232,188,121,200));p.drawRoundedRect(QRectF(first,mid-thick/2,at-first,thick),thick/2,thick/2)
        p.setBrush(amber);radius=5.5 if active else 4;p.drawEllipse(QPointF(at,mid),radius,radius)
        # Back to the present.
        x=self.width()-mid-4;p.setBrush(button)
        p.drawPolygon(QPolygonF([QPointF(x-5,mid-4.5),QPointF(x-5,mid+4.5),QPointF(x+2,mid)]));p.drawRect(QRectF(x+3,mid-4.5,2,9))
        if self._font is None:
            font=QFont(ui_font());font.setPixelSize(11);self._font=font
        p.setFont(self._font);p.setPen(QColor('#ecd9b4' if reviewing else '#93adbd'))
        text=f'{float(w.controller.physics.data.time)-w._present["time"]:+.1f} s' if reviewing else tr('当前')
        p.drawText(QRectF(last+8,0,self.LABEL,self.height()),Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter,text)


class HudDeck(QWidget):
    def __init__(self,w):
        super().__init__();self.setObjectName('hudDeck');self.workbench=w;self.panels=[];self.hud_visible=True;self.readouts_visible=True;self._last_overview=0
        self.canvas=w.canvas;self.canvas.setParent(self);self.canvas.setMinimumSize(1,1);self.canvas.setStyleSheet('background:#02060c;border:0;');self.canvas.hud_mode=True
        self.top=HudPanel('ASTERDOCK / MISSION CONTROL',self);self.top.collapse.hide();self.top.heading.setObjectName('hudBrand')
        self.top.content.setContentsMargins(10,3,10,8)
        w.description.setParent(self.top);w.description.hide()
        w.scene_combo.setToolTip(w.description.text())
        self.version=QLabel(f'WORMLAB {__version__}   /   ORBITAL ROBOTICS');self.version.setObjectName('subtitle');self.top.layout().itemAt(0).widget().layout().insertWidget(1,self.version)
        # The language the window is shown in: the button names the other one, and switches to it at once.
        self.language=QPushButton();self.language.setObjectName('hudCollapse');self.language.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.language.clicked.connect(lambda:self.switch_language());self.top.layout().itemAt(0).widget().layout().insertWidget(2,self.language);self.show_language()
        # One row, grouped left to right: which scene, run it, how it is shown, how fast.
        def divider():
            line=QFrame();line.setFixedSize(1,20);line.setStyleSheet('background:rgba(125,176,202,70);border:0;');return line
        row=QHBoxLayout();row.setSpacing(8);w.scene_combo.setMinimumWidth(180);row.addWidget(w.scene_combo,1)
        w.start_button.setText(tr('运行路线 / Enter'));w.start_button.setToolTip(tr('Enter：运行所选场景的路线；单步完成后按下则自当前步继续连续运行。输入框获得焦点时，Enter 用于确认输入。'))
        w.step_button.setText(tr('单步 / ⇧Enter'));w.stop_button.setText(tr('停止 / Esc'))
        for button in (w.start_button,w.step_button,w.pause_button,w.stop_button):row.addWidget(button)
        row.addWidget(divider())
        w.loop_box.setText(tr('循环路线'));w.follow_box.setText(tr('镜头跟随'))
        for box in (w.loop_box,w.follow_box):row.addWidget(box)
        row.addWidget(divider())
        w.speed.setFixedWidth(118);row.addWidget(w.speed)
        presets=QHBoxLayout();presets.setSpacing(4)
        for rate in w.PLAYBACK_PRESETS:
            preset=QPushButton(f'{rate}×');preset.setObjectName('hudRailButton');preset.setFixedWidth(40);preset.setToolTip(tr('快放 {rate} 倍',rate=rate))
            preset.clicked.connect(lambda checked=False,rate=rate:w.speed.setValue(rate));presets.addWidget(preset)
        row.addLayout(presets)
        self.top.content.addLayout(row)
        self.left=HudPanel(tr('操控 / FLIGHT CONTROL'),self);self.left.content.setContentsMargins(0,0,0,0)
        # The rail on the left chooses the page; the panel's heading names it.
        w.tabs.tabBar().hide();w.tabs.setMinimumWidth(0);w.tabs.setMaximumWidth(16777215);self.left.content.addWidget(w.tabs)
        self.telemetry=HudPanel(tr('导航 / DOCKING STATUS'),self)
        for item in (w.metrics,w.status,w.planning_metrics):self.telemetry.content.addWidget(item)
        self.overview=HudPanel(tr('锚点概览 / OVERVIEW'),self)
        self.anchor_table=AnchorTable();self.anchor_table.setColumnCount(3);self.anchor_table.setHeaderLabels([tr('锚点'),tr('距离 / mm'),tr('状态')])
        self.anchor_table.setRootIsDecorated(False);self.anchor_table.setIndentation(0);self.anchor_table.setUniformRowHeights(True)
        header=self.anchor_table.header();header.setStretchLastSection(False)
        header.setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1,QHeaderView.ResizeMode.Fixed);header.setSectionResizeMode(2,QHeaderView.ResizeMode.Fixed);self.fit_anchor_columns()
        self.anchor_table._on_dirty=self.canvas.update
        self.anchor_table.itemClicked.connect(lambda item,col:w.select_anchor(item.data(0,Qt.ItemDataRole.UserRole)))
        self.overview.content.addWidget(self.anchor_table)
        self.eye_panel=HudPanel(tr('末端图像 / END CAMERA'),self)
        w.eye_title.setStyleSheet('font-size:12px;color:#9fbccd;');w.eye_title.setWordWrap(True);self.eye_panel.content.addWidget(w.eye_title)
        w.eye.setMinimumSize(1,1);w.eye.setMaximumHeight(16777215)
        self.eye_panel.content.addWidget(w.eye,1)
        self.log_panel=HudPanel(tr('事件 / EVENT LOG'),self);w.logs.setMaximumHeight(16777215);self.log_panel.content.addWidget(w.logs)
        self.gauges=JointReadout(w,self);self.host=HostReadout(w,self);self.history=HistoryBar(w,self)
        self.footer=w.footer;self.footer.setParent(self);self.footer.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.footer.setStyleSheet('color:#8da9bb;font-size:12px;background:transparent;')
        self._last_layout_key=None
        for overlay in (self.gauges,self.host,self.history,self.footer,w.metrics,w.dock_label,self.anchor_table,w.eye):
            if hasattr(overlay,'_gpu_active'):overlay._gpu_active=True
        self.canvas.hud_painter=self.paint_gpu_overlays
        self.hint=QLabel(tr('右键旋转 · 滚轮缩放并保留跟随   /   F9 底部仪表 · F10 收起界面 · {fullscreen} 全屏',fullscreen='F11'),self);self.hint.setStyleSheet('color:rgba(177,206,221,180);font-size:12px;');self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter);self.hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        # What was asked for and turned down is said here, over the view, whichever page is open.
        self.notice=QLabel('',self);self.notice.setObjectName('hudNotice');self.notice.setWordWrap(True);self.notice.setAlignment(Qt.AlignmentFlag.AlignCenter);self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.setStyleSheet('background:rgba(74,40,8,238);color:#ffe3b3;border:1px solid #f0a23c;border-radius:4px;padding:9px 16px;font-size:13px;');self.notice.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents);self.notice.hide()
        self._notice_timer=QTimer(self);self._notice_timer.setSingleShot(True);self._notice_timer.timeout.connect(self.notice.hide)
        self.rail=HudPanel('SYS',self);self.rail.collapse.hide();self.rail.content.setContentsMargins(4,7,4,7)
        self.rail.heading.setAlignment(Qt.AlignmentFlag.AlignCenter);self.rail.layout().itemAt(0).widget().layout().setContentsMargins(1,4,1,4)
        # One button to a page. The rail lists them in the order they are used in; rail_buttons keeps them by page number.
        self.rail_buttons=[None]*len(self.PAGES)
        for page in self.RAIL:
            label,_,tip=self.PAGES[page];button=QPushButton(tr(label));button.setObjectName('hudRailButton');button.setCheckable(True);button.setMinimumHeight(32);button.setToolTip(tr(tip))
            button.clicked.connect(lambda checked=False,n=page:self.select_tab(n));self.rail.content.addWidget(button);self.rail_buttons[page]=button
        w.tabs.currentChanged.connect(self.tab_changed);self.tab_changed(w.tabs.currentIndex())
        w.tabs.widget(w.CONTROL_PAGE).verticalScrollBar().valueChanged.connect(self.canvas.update)
        self.panels=[self.top,self.left,self.telemetry,self.overview,self.eye_panel,self.log_panel,self.rail]
        for panel in self.panels:panel.collapsed_changed.connect(self.layout_hud)
        # F11 belongs to the system on macOS, so the platform's own full-screen
        # key is offered as well; elsewhere the two are the same key.
        native=QKeySequence(QKeySequence.StandardKey.FullScreen)
        keys={QKeySequence('F11').toString():QKeySequence('F11'),native.toString():native}
        self._shortcuts=[QShortcut(QKeySequence('F10'),w),*(QShortcut(key,w) for key in keys.values())]
        self._shortcuts[0].activated.connect(self.toggle_hud)
        for shortcut in self._shortcuts[1:]:shortcut.activated.connect(self.toggle_fullscreen)
        self._readouts_shortcut=QShortcut(QKeySequence('F9'),w);self._readouts_shortcut.activated.connect(self.toggle_readouts)
        fullscreen=' / '.join(key.toString(QKeySequence.SequenceFormat.NativeText) for key in keys.values())
        self.hint.setText(tr('右键旋转 · 滚轮缩放并保留跟随   /   F9 底部仪表 · F10 收起界面 · {fullscreen} 全屏',fullscreen=fullscreen))
        self.canvas.lower()

    def notify(self,text,seconds=9.):
        """Say something over the view for a while: why a request was turned down, or what was done in its place."""
        self.notice.setText(tr(text));self.layout_hud();self.notice.show();self.notice.raise_();self._notice_timer.start(int(seconds*1000))

    def fit_anchor_columns(self):
        """Widen the distance and status columns to what they say in the language in use, never narrower than in Chinese."""
        font=QFont(ui_font());font.setPixelSize(12);fm=QFontMetrics(font)
        statuses=[tr('{occupied} 支撑',occupied='A'),tr('未标定'),tr('目标'),tr('可用')]
        self.anchor_table.setColumnWidth(1,max(76,fm.horizontalAdvance(tr('距离 / mm'))+16))
        self.anchor_table.setColumnWidth(2,max(68,max(fm.horizontalAdvance(text) for text in statuses)+16))

    def show_language(self):
        other='en' if i18n.current()==i18n.SOURCE else i18n.SOURCE
        self.language.setText(i18n.LANGUAGES[other]);self.language.setToolTip(tr('切换界面语言（中文 / English）：立即生效，并保存为本机设置'))

    def switch_language(self,language=None):
        """Show the window in the other language, or the one given, at once; and keep the choice on this machine.

        Only what is shown changes: what is recorded, logged or written stays in Chinese.
        """
        w=self.workbench;before=i18n.current()
        after=i18n.use(language or ('en' if before==i18n.SOURCE else i18n.SOURCE))
        if w.local is not None:
            w.local.language=None if after==i18n.SOURCE else after;w.local.save()
        if after==before:return
        i18n.retranslate(w,before,after)
        w.show_log();self.tab_changed(w.tabs.currentIndex());self.show_language();self.fit_anchor_columns()
        # Lists and notes the window writes only when what they show changes are written again in the new language.
        w.sync_lists();w.fill_robots();w.sync_environment_controls();w.refresh_tools();w.show_state();w.show_benchmark()
        if getattr(w,'_eval_wait',None) is None:w.show_evaluation()
        if w.episode is not None:w.refresh_review()
        for box in (w.loop_box,w.follow_box):box.setMinimumWidth(box.fontMetrics().horizontalAdvance(box.text())+34)
        # The panels size to their new texts before they are placed.
        QCoreApplication.sendPostedEvents(None,QEvent.Type.LayoutRequest)
        w.refresh();self.layout_hud();QTimer.singleShot(0,self.layout_hud)

    def select_tab(self,index):
        if self.left.collapsed:self.left.toggle()
        self.left.show();self.workbench.tabs.setCurrentIndex(index)

    #: The pages of the left panel by number: the rail's label, the panel's heading, and what the page is for.
    PAGES=((N_('环境'),N_('环境 / ENVIRONMENT'),N_('在轨环境、关节速度、表面尺寸、光照与启动设置')),(N_('姿态'),N_('姿态 / POSTURE'),N_('关节姿态的选取权重与基座回正')),
           (N_('操控'),N_('操控 / FLIGHT CONTROL'),N_('活动端目标设定、路径规划、对接与支撑交接')),(N_('锚点'),N_('锚点与路线 / ROUTE'),N_('锚点增删、行走路线编排与场景保存')),
           (N_('录制'),N_('录制与回看 / RECORD'),N_('片段录制、回看与标注')),(N_('任务'),N_('任务与作业部 / TASKS'),N_('任务执行、技能卡、文本指令、作业部换装与故障注入')),
           (N_('策略'),N_('策略 / POLICY'),N_('由已训练策略操控机器人，支持人工接管与同步录制')),(N_('标定'),N_('标定 / CALIBRATION'),N_('在带误差实验台上实测登记锚点并生成标定场景')),
           (N_('资源'),N_('机器人与场景 / LIBRARY'),N_('机器人型号选择、场景库与模型导入')),(N_('数据'),N_('示范与数据集 / DATA'),N_('自动示范、片段库管理、数据集划分与导出')),
           (N_('评测'),N_('评测 / EVALUATION'),N_('评测基准、策略评测与已训练模型列表')),(N_('状态'),N_('实时状态 / STATE'),N_('控制后端、操控来源、当前观测与请求记录')))
    #: The order of the rail: which robot and which scene first, then the settings, driving by hand, by task and by policy, then what is recorded,
    #: what is made of the recordings, how well it all does, and what is going on inside.
    RAIL=(8,0,1,2,3,5,6,7,4,9,10,11)

    def tab_changed(self,index):
        self.left.heading.setText(tr(self.PAGES[index][1]))
        for i,button in enumerate(self.rail_buttons):button.setChecked(i==index)
        self.canvas.update()

    def toggle_fullscreen(self):
        if self.workbench.isFullScreen():
            if getattr(self,'_restore_maximized',False):self.workbench.showMaximized()
            else:self.workbench.showNormal()
        else:
            self._restore_maximized=self.workbench.isMaximized();self.workbench.showFullScreen()

    def toggle_hud(self):
        self.hud_visible=not self.hud_visible
        # Clean view shows the scene alone. The same key brings everything
        # back, and Esc still stops the robot while nothing is on screen.
        for widget in (*self.panels,self.footer,self.hint):widget.setVisible(self.hud_visible)
        self.history.sync();self.canvas.clean=not self.hud_visible;self.canvas.update()
        self.layout_hud()

    def toggle_readouts(self):
        """The joints and the host's offset along the bottom, out of the way of the scene or back."""
        self.readouts_visible=not self.readouts_visible;self.layout_hud()

    def resizeEvent(self,event):
        super().resizeEvent(event);self.layout_hud()

    def layout_hud(self):
        width,height=self.width(),self.height()
        rail_width=max(58,self.rail.sizeHint().width());left_x=12+rail_width+12
        left=max(300,min(330,round(width*.225)));right=max(282,min(346,round(width*.235)))
        top=102;bottom=28;eye_height=min(245,max(200,round(height*.24)))
        self.top.place(left_x,12,width-left_x-14,78);self.rail.place(12,top,rail_width,self.rail.sizeHint().height())
        self.left.place(left_x,top,left,max(230,height-top-eye_height-bottom-12))
        # Under a folded left panel the end camera moves up to it, folded or not.
        self.eye_panel.place(left_x,top+self.left.header_height+12 if self.left.collapsed else height-eye_height-bottom,left,eye_height)
        telemetry_height=self.telemetry.heightForWidth(right)
        if telemetry_height<0:telemetry_height=self.telemetry.sizeHint().height()
        self.telemetry.place(width-right-14,top,right,telemetry_height)
        rows=min(7,max(3,len(self.workbench.controller.scene.anchors)))
        overview_y=top+(32 if self.telemetry.collapsed else telemetry_height)+12
        overview_height=min(rows*24+77,max(105,height-bottom-overview_y-132))
        self.overview.place(width-right-14,overview_y,right,overview_height)
        log_y=overview_y+self.overview.height()+12
        self.log_panel.place(width-right-14,log_y,right,height-bottom-log_y)
        available=width-(left_x+left+14)-(right+28)
        # While it floats, the host's offset stands to the right of the joints,
        # or above them where the window is too narrow for both side by side.
        floating=self.workbench.controller.environment["floating_base"];room=HostReadout.WIDTH+10
        beside=room if floating and available>=310+room else 0;above=HostReadout.HEIGHT+10 if floating and not beside else 0
        gauge_width=min(500,max(310,available-beside));block=gauge_width+beside
        gauge_x=max(left_x+left+12,min((width-block)//2,width-right-26-block));gauge_y=height-bottom-200
        self.gauges.setGeometry(gauge_x,gauge_y,gauge_width,200)
        readouts=self.hud_visible and self.readouts_visible;self.gauges.setVisible(readouts);self.host.setVisible(floating and readouts)
        if beside:self.host.setGeometry(gauge_x+gauge_width+10,height-bottom-HostReadout.HEIGHT,HostReadout.WIDTH,HostReadout.HEIGHT)
        else:self.host.setGeometry(gauge_x+gauge_width-HostReadout.WIDTH,gauge_y-above,HostReadout.WIDTH,HostReadout.HEIGHT)
        # The hint is centred over the gauges, as wide as it needs within the room between the side panels.
        hint_width=min(max(gauge_width,self.hint.sizeHint().width()),width-right-14-12-(left_x+left+12));hint_x=max(left_x+left+12,min(gauge_x+(gauge_width-hint_width)//2,width-right-26-hint_width))
        self.hint.setGeometry(hint_x,gauge_y-above-31 if self.readouts_visible else height-bottom-25,hint_width,25)
        between=left_x+left+12;room=max(0,width-right-14-12-between);strip=min(HistoryBar.WIDTH,room)
        self.history.setGeometry(between+(room-strip)//2,top,strip,HistoryBar.HEIGHT)
        wide=max(120,min(620,room));self.notice.setFixedWidth(wide);self.notice.setGeometry(between+(room-wide)//2,top+HistoryBar.HEIGHT+10,wide,self.notice.heightForWidth(wide))
        self.footer.setGeometry(left_x,height-23,width-left_x-14,20)
        self.canvas.setGeometry(self.rect());self.canvas.update()
        self._last_layout_key=self._layout_key()

    def _layout_key(self):
        c=self.workbench.controller
        return (self.width(),self.height(),self.telemetry.heightForWidth(max(1,self.telemetry.width())),bool(c.environment["floating_base"]),len(c.scene.anchors))

    def _canvas_origin(self,widget):
        return widget.mapTo(self,QPoint(0,0))-self.canvas.pos()

    def _canvas_clip(self,widget):
        rect=widget.rect();cur=widget;parent=cur.parentWidget()
        while parent is not None and cur is not self:
            rect=rect.translated(cur.pos()).intersected(parent.rect())
            if rect.isEmpty():return rect
            cur=parent;parent=cur.parentWidget()
        return rect.translated(-self.canvas.pos()).intersected(self.canvas.rect())

    def gpu_cutout_widgets(self):
        return (self.gauges,self.host,self.history,self.footer,self.workbench.metrics,self.workbench.dock_label,self.anchor_table.viewport())

    def paint_gpu_overlays(self,painter):
        if not self.hud_visible:return
        w=self.workbench
        overlays=((self.gauges,self.gauges.draw_gpu,True),(self.host,self.host.draw_gpu,True),(self.history,self.history.draw_gpu,True),
                  (self.footer,getattr(self.footer,'draw_gpu',None),False),(w.metrics,getattr(w.metrics,'draw_gpu',None),False),
                  (w.dock_label,getattr(w.dock_label,'draw_gpu',None),False),(self.anchor_table.viewport(),self.anchor_table.draw_gpu,False),
                  (w.eye,w.eye.draw_gpu,True))
        for widget,drawer,aa in overlays:
            if drawer is None or not widget.isVisible():continue
            clip=self._canvas_clip(widget)
            if clip.isEmpty():continue
            origin=self._canvas_origin(widget)
            painter.save();painter.setRenderHint(QPainter.RenderHint.Antialiasing,aa)
            painter.setClipRect(clip);painter.translate(origin);drawer(painter);painter.restore()

    def update_state(self):
        # The traces are histories of the present; a past instant on show adds nothing to them.
        if not self.workbench.reviewing:self.gauges.record();self.host.record()
        if not self.gauges._gpu_active:self.gauges.update()
        if not self.host._gpu_active:self.host.update()
        self.history.sync();now=time.perf_counter()
        if now-self._last_overview<.2:return
        self._last_overview=now;c=self.workbench.controller;anchors=c.scene.anchors
        tip=c.physics.tcp(c.free_end)[:3,3];rows=[]
        for a in anchors:
            occupied=next((e for e in ('A','B') if c.attached[e] and c.anchor_ids[e]==a.id),None)
            dist=f'{np.linalg.norm(a.pose[:3,3]-tip)*1000:.0f}'
            status=tr('{occupied} 支撑',occupied=occupied) if occupied else tr('未标定') if not a.surveyed else tr('目标') if a.id==c.selected_anchor_id else tr('可用')
            colour='#7ddbc5' if occupied else '#e0be85' if a.id==c.selected_anchor_id else '#829faf'
            rows.append((a.id,a.name,dist,status,colour,a.id==c.selected_anchor_id))
        rebuilt=self.anchor_table.sync_rows(rows)
        if rebuilt or self._layout_key()!=self._last_layout_key:self.layout_hud()


def install_hud(w):
    previous=w.takeCentralWidget();deck=HudDeck(w);w.setCentralWidget(deck);w.hud=deck
    previous.hide();previous.deleteLater();w.setStyleSheet(HUD_STYLE.replace('UI-FONT',ui_font()))
    # The boxes were sized before the style gave them their font.
    for box in (w.loop_box,w.follow_box):
        box.ensurePolished();box.setMinimumWidth(box.fontMetrics().horizontalAdvance(box.text())+34)
    deck.layout_hud()
