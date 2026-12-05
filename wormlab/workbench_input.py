"""What the operator does by hand, turned into requests to the controller.

Keys, the dragged handle, the pose fields and the joint bars all end in an
intent submitted to the controller; none of them commands it directly. A
gamepad or any other device belongs here: it is read here and submits the
same intents.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
from PySide6.QtCore import QEvent,Qt
from PySide6.QtWidgets import QApplication,QCheckBox,QComboBox,QDoubleSpinBox,QLineEdit,QPlainTextEdit

from .gamepad import Gamepad,describe
from .i18n import N_,tr
from .intent import EndPose,JointTarget,Refused


class HandInput:
    """The hand-driven part of the window. It is mixed into the window and uses its panels, its controller and its view."""

    def _init_input(self):
        # Movement keys held down, and the modifiers held with them.
        self._keys=set();self._key_modifiers=Qt.KeyboardModifier.NoModifier
        # What the hand asks for and has not been submitted yet, who asked, and when the last one went in.
        # The target itself is the controller's: it is written there, where the request is taken up, and only read here.
        self._live_pending=None;self._live_source="panel";self._last_live=0
        # The gamepad, once it has been asked for, and whether it answered when it was last read.
        self.gamepad=None;self._pad_connected=False

    def build_device_controls(self,layout):
        """The switches for the docking assist and the gamepad, added to the manual-control panel."""
        self.assist_box=QCheckBox(tr("对接辅助（接近锚点时向对接轴收敛）"));self.assist_box.toggled.connect(self.set_assist);layout.addWidget(self.assist_box)
        self.assist_box.setToolTip(tr("活动端进入锚点上方区域后，下压动作先将目标引导至对接轴并校正姿态，再沿轴下行；接近锚点时自动减速。\n仅修正手动给定的目标，安全检查不变。末端相机画面显示对准偏差。"))
        self.gamepad_box=QCheckBox(tr("启用手柄"));self.gamepad_box.toggled.connect(self.set_gamepad);layout.addWidget(self.gamepad_box)
        self.gamepad_box.setToolTip(tr("手柄指令经与键盘、鼠标相同的入口提交并接受安全检查。长按 Back 为急停，该键位固定，不可改键。"))

    def set_assist(self,on):
        if self.controller.assist_on!=bool(on):self.controller.set_assist(on)
        self.refresh()

    def set_gamepad(self,on):
        """Find the pad when it is asked for; say so if there is no way to read one."""
        if not on:
            self._pad_connected=False;self.gamepad_box.setText(tr("启用手柄"));return
        try:
            if self.gamepad is None:self.gamepad=Gamepad()
            if not self.gamepad.open():raise Refused(N_("本机未安装可用的手柄读取库"))
        except Exception as exc:
            self.gamepad_box.blockSignals(True);self.gamepad_box.setChecked(False);self.gamepad_box.blockSignals(False);self.error(exc)

    def gamepad_tick(self,now,dt):
        """Read the pad and pass on what it asks for. The emergency stop goes through whatever else is going on."""
        if self.gamepad is None or not self.gamepad_box.isChecked():return
        pad=self.gamepad;idle=not self._busy and not self.occupied
        if not idle:
            # A plan being made or a task running: only the emergency stop is listened to, and the hold that takes over from a policy with the sticks that go with it.
            state=pad.backend.poll();taking=pad.taking_over(state)
            if state is not None and not state.pressed("back") and not (taking and str(self.controller.intent_source or "").startswith("policy:") or self.controller.takeover):state=type(state)()
            done=pad.feed(self.controller,state,now,dt)
        else:done=pad.poll(self.controller,now,dt)
        self._pad_connected=done["connected"];drive=self.pad_drive()
        self.gamepad_box.setText(tr("启用手柄（{drive}）",drive=drive) if drive else tr("启用手柄（未连接）"))
        # Once the pad is listened to, the switch's tip is its table, in the language shown now.
        tip=tr(describe(pad.table))
        if self.gamepad_box.toolTip()!=tip:self.gamepad_box.setToolTip(tip)
        if done["stopped"]:self.stop_all();return
        if self.assist_box.isChecked()!=self.controller.assist_on:self.assist_box.setChecked(self.controller.assist_on)
        if done["submitted"]:
            if self.object_mode.currentIndex()!=0:self.object_mode.setCurrentIndex(0)
            self._live_pending=None;self._plan=None;self._token+=1
            self.show_pose(self.controller.target);self.canvas.update();self.refresh()

    def pad_drive(self):
        """How the pad drives the end, as the window says it: in which frame and how fast; None when no pad answered when it was last read."""
        pad=self.gamepad
        if pad is None or not self._pad_connected:return None
        return tr("末端坐标 · {speed:.0f} mm/s",speed=pad.speed_m_s*1000) if pad.frame=="end" else tr("场景坐标 · {speed:.0f} mm/s",speed=pad.speed_m_s*1000)

    def alignment_mark(self):
        """What the end-camera view shows of the docking assist: where the anchor's seat lies in the picture and how far off its line the end is."""
        c=self.controller;error=c.alignment()
        if error is None:return None
        camera=self.view.first_person_calibration(c.free_end,status=self.view.eye_status[c.free_end]);world=np.asarray(camera["camera_optical_to_world"]);focal=camera["intrinsics"][0][0]
        seat=world[:3,:3].T @ (np.asarray(error["seat"])-world[:3,3])
        pixel=None if seat[2]<=1e-3 else (float(.5+focal*seat[0]/seat[2]/camera["width"]),float(.5+focal*seat[1]/seat[2]/camera["height"]))
        if pixel is not None and not (0<=pixel[0]<=1 and 0<=pixel[1]<=1):pixel=None
        return {"pixel":pixel,"on_line":error["on_line"],"text":tr("{anchor} · 偏 {across:.1f} mm · 距 {height:.0f} mm · 角 {angle:.1f}°",anchor=error['anchor'],across=error['across_m']*1000,height=error['height_m']*1000,angle=error['angle_deg'])}

    @property
    def hands_off(self):
        """Whether the robot is not to be driven by hand just now: a plan is being made, or something else drives and nobody has taken over from it."""
        return self._busy or (self.occupied and not self.controller.takeover)

    def live_tick(self,now):
        """Submit what the hand asks for, some thirty times a second, and show the target the controller took up."""
        if self._live_pending is None or now-self._last_live<self.LIVE_PERIOD_S or self.hands_off:return
        asked=self._live_pending;self._last_live=now
        # A handle still held keeps asking for where it was dragged to, so the end comes all the way there; a key asks once for each stretch it was down.
        if self._live_source!="mouse" or self.canvas.drag is None:self._live_pending=None
        if self.controller.phase not in ("IDLE","JOGGING"):
            self._live_pending=None;return
        before=self.controller.target.copy();self.controller.submit(EndPose(self._live_source,asked,led=True))
        if not np.array_equal(before,self.controller.target):
            self._plan=None;self._token+=1;self.show_pose(self.controller.target);self.canvas.update();self.refresh()

    #: How often a hand-led request is submitted, s.
    LIVE_PERIOD_S=.03

    def input_changed(self,*_):
        if self._building or self._writing:return
        self.apply_pose(self.displayed_pose(),live=False)

    def pose_edited(self,pose):
        self.apply_pose(pose,live=True,source="mouse")

    def apply_pose(self,pose,live=False,source="panel"):
        if self.hands_off or self.controller.phase in ("MOVING","TRANSFER"):
            return
        try:
            if self.object_mode.currentIndex()==1:
                if self.recorder is not None:self.end_record()
                self.controller.edit_anchor(self.canvas.selected_anchor,pose)
                self.sync_surface_controls()
                self._token+=1;self._plan=None
                self._scene_cache[self.controller.scene.id]=self.controller.scene.clone()
            else:
                if live and self.live_box.isChecked():
                    # With the arm following, the hand only asks. Where the target goes is settled where the request is taken up, and shown from there.
                    self._live_pending=pose.copy();self._live_source=source;return
                self.controller.set_target(pose);self._token+=1;self._plan=None
            self.show_pose(pose);self.canvas.update();self.refresh()
        except Exception as exc:self.error(exc)

    def clear_keyboard(self,*_):
        self._keys.clear();self._key_modifiers=Qt.KeyboardModifier.NoModifier;self._scrub=None

    def eventFilter(self,watched,event):
        if event.type() in (QEvent.Type.WindowDeactivate,QEvent.Type.ApplicationDeactivate):self.clear_keyboard()
        if not hasattr(watched,"window") or watched.window() is not self:return False
        text_entry=(QLineEdit,QPlainTextEdit,QDoubleSpinBox,QComboBox)
        if event.type()==QEvent.Type.FocusIn and isinstance(watched,text_entry):self.clear_keyboard()
        if event.type() not in (QEvent.Type.KeyPress,QEvent.Type.KeyRelease):return False
        key=event.key();pressed=event.type()==QEvent.Type.KeyPress
        if key==Qt.Key.Key_Escape and pressed:self.stop_all();return True
        editing=isinstance(QApplication.focusWidget(),text_entry)
        if key in (Qt.Key.Key_Return,Qt.Key.Key_Enter):
            if event.modifiers()&(Qt.KeyboardModifier.ControlModifier|Qt.KeyboardModifier.AltModifier|Qt.KeyboardModifier.MetaModifier):return False
            focus=QApplication.focusWidget()
            if isinstance(focus,(QLineEdit,QPlainTextEdit,QDoubleSpinBox)):return False
            if isinstance(focus,QComboBox) and (focus.isEditable() or focus.view().isVisible()):return False
            button=self.step_button if event.modifiers()&Qt.KeyboardModifier.ShiftModifier else self.start_button
            if pressed and not event.isAutoRepeat() and button.isEnabled():button.click()
            return True
        if key in (Qt.Key.Key_Tab,Qt.Key.Key_Backtab) and not editing:
            # Tab steps to the next playback preset and round again; in a field it still moves between fields.
            if pressed:
                rates=self.PLAYBACK_PRESETS;back=key==Qt.Key.Key_Backtab;now=self.speed.value()
                self.speed.setValue(next((rate for rate in rates[::-1] if rate<now),rates[-1]) if back else next((rate for rate in rates if rate>now),rates[0]))
            return True
        if key in (Qt.Key.Key_Left,Qt.Key.Key_Right) and not editing and (self._scrub or self.paused and len(self._history)>1):
            # A tap moves one instant; holding runs on. Left is back, right is forward, up to the present.
            direction=-1 if key==Qt.Key.Key_Left else 1
            if event.isAutoRepeat():return True
            if pressed:self._scrub=[direction,0.,0.];self.seek(max(self.shown_instant+direction,0))
            elif self._scrub and self._scrub[0]==direction:self._scrub=None
            return True
        if key==Qt.Key.Key_Space and self.pausable and not editing:
            # Looking back, Space plays the history or holds it and Shift+Space carries on with the motion; otherwise Space pauses and continues.
            if pressed and not event.isAutoRepeat():
                if self.reviewing and not event.modifiers()&Qt.KeyboardModifier.ShiftModifier:self.toggle_replay()
                else:self.toggle_pause()
            return True
        modifier_keys={Qt.Key.Key_Shift:Qt.KeyboardModifier.ShiftModifier,Qt.Key.Key_Control:Qt.KeyboardModifier.ControlModifier,Qt.Key.Key_Alt:Qt.KeyboardModifier.AltModifier}
        if key in modifier_keys:
            if not event.isAutoRepeat():
                flag=modifier_keys[key];self._key_modifiers=event.modifiers()
                self._key_modifiers=(self._key_modifiers|flag) if pressed else (self._key_modifiers&~flag)
            return False
        movement_keys={Qt.Key.Key_W,Qt.Key.Key_A,Qt.Key.Key_S,Qt.Key.Key_D,Qt.Key.Key_Q,Qt.Key.Key_E}
        if key not in movement_keys:return False
        if event.isAutoRepeat():return self.keyboard_box.isChecked() and not editing
        if not pressed:
            held=key in self._keys;self._keys.discard(key);self._key_modifiers=event.modifiers()
            return held and not editing
        if not self.keyboard_box.isChecked() or editing:
            self.clear_keyboard();return False
        self._keys.add(key);self._key_modifiers=event.modifiers();return True

    def keyboard_tick(self,dt):
        # The canvas shows which way the rotation keys turn while Ctrl is down.
        self.canvas.rotation_keys=bool(self._key_modifiers&Qt.KeyboardModifier.ControlModifier) and self.keyboard_box.isChecked();self.canvas.turning=None
        if not self._keys or not self.keyboard_box.isChecked():return
        mapping={Qt.Key.Key_W:(2,1),Qt.Key.Key_S:(2,-1),Qt.Key.Key_A:(0,-1),Qt.Key.Key_D:(0,1),Qt.Key.Key_Q:(1,1),Qt.Key.Key_E:(1,-1)}
        vector=np.zeros(3)
        for key in self._keys:
            axis,sign=mapping[key];vector[axis]+=sign
        if not vector.any():return
        fine=.2 if self._key_modifiers&Qt.KeyboardModifier.AltModifier else 1.
        rotation=bool(self._key_modifiers&Qt.KeyboardModifier.ControlModifier)
        translation=bool(self._key_modifiers&Qt.KeyboardModifier.ShiftModifier)
        if not rotation and not translation:
            self.observer_manipulated('pan')
            vector/=max(1.,float(np.linalg.norm(vector)))
            self.view.translate_observer(vector[0]*.6*dt*fine,vector[1]*.6*dt*fine,vector[2]*.6*dt*fine)
            self.canvas.update();return
        if self.hands_off or self.controller.phase not in ("IDLE","JOGGING","HELD"):return
        if self.object_mode.currentIndex()!=0:self.object_mode.setCurrentIndex(0)
        # What the keys ask for goes on from what was asked last, if that has not gone in yet.
        pose=(self.controller.target if self._live_pending is None else self._live_pending).copy()
        if rotation:
            self.canvas.turning=vector.copy()
            # About the same axes the handles on the canvas turn about.
            pose[:3,:3]=Rotation.from_rotvec(self.canvas.axes(pose) @ vector*np.deg2rad(20)*dt*fine).as_matrix() @ pose[:3,:3]
        else:pose[:3,3]+=self.key_axes() @ vector*.06*dt*fine
        self.apply_pose(pose,live=True,source="keyboard")

    def key_axes(self):
        """Which way the keys move the target, as columns in the scene frame: D to the observer's right, Q up, W away from the observer.

        The same keys move the view the same ways. For the target, away and
        to the right are taken level with the scene's floor and up square to
        it, so W and A move it over the floor however steeply it is looked at.
        """
        host=self.controller.physics.host_pose()[:3,:3];_,up,forward=(host.T @ axis for axis in self.view.observer_axes());lift=np.array([0.,0.,1.])
        # Looked at from straight above or below, what is away over the floor is what is up the screen.
        ahead=forward-(forward @ lift)*lift
        if np.linalg.norm(ahead)<.2:ahead=(up-(up @ lift)*lift)*(1. if forward @ lift<0 else -1.)
        ahead/=np.linalg.norm(ahead)
        return np.column_stack((np.cross(ahead,lift),lift,ahead))

    def manual_joints_available(self):
        return not self.hands_off and self.controller.phase in ("IDLE","JOGGING") and self.object_mode.currentIndex()==0 and sum(self.controller.attached.values())==1

    def set_joint_angle(self,index,angle_deg):
        if not self.manual_joints_available():return False
        try:
            c=self.controller
            goal=(c._jog_goal if c.phase=="JOGGING" and c._jog_goal is not None else c.physics.desired).copy()
            goal[index]=np.deg2rad(angle_deg)
            self._live_pending=None;self.clear_keyboard()
            verdict=c.submit(JointTarget("panel",goal))
            if verdict.refused:raise Refused(verdict.reason)
            if not verdict:self.refresh();return False
            self._plan=None;self._token+=1
            self.show_pose(c.target);self.refresh();self.canvas.update()
            return True
        except Exception as exc:self.error(exc);return False
