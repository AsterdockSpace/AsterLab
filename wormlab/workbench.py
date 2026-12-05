from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import time
import traceback
import uuid

import numpy as np
from scipy.spatial.transform import Rotation
from PySide6.QtCore import QCoreApplication,QEvent,QPoint,QTimer,Qt,QUrl
from PySide6.QtGui import QDesktopServices,QFont,QTextCursor
from PySide6.QtWidgets import (QAbstractItemView,QApplication,QCheckBox,QComboBox,QDoubleSpinBox,QFileDialog,QInputDialog,QGridLayout,QHBoxLayout,QLabel,QLineEdit,QListWidget,QListWidgetItem,QMainWindow,QPlainTextEdit,QPushButton,QScrollArea,QSizePolicy,QSplitter,QTabWidget,QVBoxLayout,QWidget)

from .hud import GpuText,HudText,install_hud
from . import __version__,catalog
from .i18n import N_,tr
from .surfaces import surface_layout,DEFAULT_MARGIN_M
from .config import ROOT
from .controller import Controller,Refused
from .intent import Resume,Stop
from .workbench_calibration import Surveying
from .workbench_data import DataKeeping
from .workbench_evaluation import Evaluating
from .workbench_history import TimeControl
from .workbench_input import HandInput
from .workbench_jobs import ToolRunning
from .workbench_library import LibraryBrowsing
from .workbench_state import StateWatching
from .workbench_tasks import TaskDriving
from .interaction import SceneCanvas,EyeCanvas
from .kinematics import inverse,pose_error,pose_from_values,pose_values
from .posture import Weights
from .settings import LocalState,posture_modes,save_posture
from .recording import WindowRecorder,validate_episode
from .rendering import View
from . import tooling
from .assets import asset_folders
from .routes import RouteRunner
from .scenarios import load_scene,scene_paths


class Workbench(HandInput,TaskDriving,TimeControl,Surveying,LibraryBrowsing,ToolRunning,DataKeeping,Evaluating,StateWatching,QMainWindow):
    """The window: it builds the panels, keeps the scene and the settings, and runs the clock.

    What the operator does by hand, the motions planned and carried out for
    them, and holding the simulation to look back over it each live in a
    module of their own and are joined here.
    """
    # Time per frame given to advancing the simulation; the rest draws it. At
    # high playback rates drawing gives way and the picture updates less often.
    # The playback rates offered as buttons, which Tab steps through.
    PLAYBACK_PRESETS=(1,5,10,20)
    STEP_BUDGET_S=.012
    FAST_STEP_BUDGET_S=.05
    FAST_PLAYBACK=8

    def __init__(self,local=None):
        super().__init__()
        # What this machine keeps for itself; None runs on the defaults and saves nothing, as the checks do.
        self.local=local;self.posture_modes=posture_modes()
        self.setWindowTitle(tr("WormLab {version} · 轨道机器人 HUD 控制台",version=__version__))
        available=QApplication.primaryScreen().availableGeometry()
        self.resize(min(1500,available.width()-35),min(980,available.height()-50))
        self.setMinimumSize(1100,720)
        # The built-in scenes, then the spacecraft that come as assets.
        self._paths=scene_paths()+[folder/"manifest.json" for folder in asset_folders()];self._scene_cache={}
        # What the environment was set to before a spacecraft, which brings its own, was opened.
        self.controller=Controller(scene=load_scene(self._paths[0]))
        # The robot on the bench: the one the program starts with, until another is chosen on the library page.
        self.robot_path=self.controller.config.path
        self.view=View(self.controller.physics,1100,680);self.controller.camera=self.end_camera
        self._init_tasks();self._init_input();self._init_history();self._init_jobs()
        self._writing=False;self._building=True;self._syncing_lists=False
        self._last_wall=time.perf_counter();self._accumulator=0
        self._last_events=0;self._last_error="";self._log_lines=deque(maxlen=220);self._painted_at_fps_update=0;self._fps=0;self._fps_at=time.perf_counter()
        self._rate=0.;self._rate_from=0.
        self.recorder=None;self._record_event_start=0;self._last_record=-1;self.last_record_path=None
        self._recordings=[]
        self._last_hud_wall=-float("inf")
        self._swap_pending=False;self._last_tick=0.
        self._last_eye_status=-float("inf");self._last_eye_end=None
        self._build_ui()
        self.canvas.frameSwapped.connect(self._on_frame_swapped)
        self._building=False;self.sync_lists();self.show_pose(self.controller.target)
        self.loop_box.setChecked(self.controller.scene.loop)
        self._start_planner()
        QApplication.instance().installEventFilter(self)
        self._screen_hooked=False
        self.timer=QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(self._watchdog_interval_ms())
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        QTimer.singleShot(0,self,self._rearm_timer)
        if self.local is not None:
            try:self.restore_local()
            except Exception as exc:self.error(f"本机设置未能恢复：{exc}")
        self.log("键位：W/S、A/D、Q/E 分别沿前后、左右、上下移动视角；加按 Shift 移动活动端，加按 Ctrl 旋转活动端，加按 Alt 微调。")
        self.refresh()

    def button(self,text,callback,kind=None):
        b=QPushButton(text);b.clicked.connect(callback)
        if kind:b.setObjectName(kind)
        return b

    def section(self,layout,text):
        label=QLabel(text);label.setObjectName("section");layout.addWidget(label)

    # Pages of the left panel, in the order of the rail beside it.
    # New pages are added at the end: a saved window setting names its page by number.
    ENVIRONMENT_PAGE,POSTURE_PAGE,CONTROL_PAGE,ANCHOR_PAGE,RECORD_PAGE,TASK_PAGE,POLICY_PAGE,CALIBRATION_PAGE,LIBRARY_PAGE,DATA_PAGE,EVALUATION_PAGE,STATE_PAGE=range(12)

    def tab(self,title):
        contents=QWidget();layout=QVBoxLayout(contents);layout.setContentsMargins(10,8,10,10);layout.setSpacing(6)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(contents)
        self.tabs.addTab(scroll,title)
        return layout

    def _build_ui(self):
        # Preserve the existing control widgets and signal wiring, then mount
        # them in the native overlay deck without changing task semantics.
        base=QWidget();self.setCentralWidget(base);outer=QVBoxLayout(base);outer.setContentsMargins(16,14,16,12);outer.setSpacing(9)
        header=QHBoxLayout();title=QLabel(tr("WormLab {version}  /  7 个单轴关节 · 固定直角 · ±190° 限位",version=__version__));title.setObjectName("title");header.addWidget(title);header.addStretch()
        self.stop_button=self.button(tr("停止并保持 / Esc"),self.stop_all,"danger");header.addWidget(self.stop_button);outer.addLayout(header)
        self.pause_button=self.button(tr("暂停 / 空格"),self.toggle_pause)
        self.pause_button.setToolTip(tr("空格：暂停或继续。演示与手动操控均可暂停，静止时亦可暂停以回溯此前的运动；路线、关节运动与支撑交接的进度保留。输入框获得焦点时不响应。\n暂停后可回溯；回溯期间空格用于回放或暂停回放，Shift+空格或本按钮返回当前时刻并继续运动。"))
        row=QHBoxLayout();self.scene_combo=QComboBox()
        for p in self._paths:self.scene_combo.addItem(load_scene(p).name,str(p))
        self.scene_combo.currentIndexChanged.connect(self.change_scene);row.addWidget(self.scene_combo,1)
        self.start_button=self.button(tr("启动场景演示"),self.start_route,"demo");row.addWidget(self.start_button)
        self.step_button=self.button(tr("步进 / Shift+Enter"),self.step_route);row.addWidget(self.step_button)
        self.step_button.setToolTip(tr("执行路线的下一步，完成后保持仿真运行并等待后续指令。一步包含一段运动及其后的对接与支撑交接。未启动时自第一步开始；连续运行中按下则在当前步完成后停于下一步之前。Enter 恢复连续运行。"))
        self.loop_box=QCheckBox(tr("持续循环"));self.loop_box.toggled.connect(self.loop_changed);row.addWidget(self.loop_box)
        self.follow_box=QCheckBox(tr('平滑跟随整机'));self.follow_box.toggled.connect(self.follow_changed);row.addWidget(self.follow_box)
        self.follow_box.setToolTip(tr('视角跟随机器人。跟随期间仍可调整：W/S/A/D/Q/E 平移视角，右键拖动旋转，滚轮缩放；调整后的位置、角度与距离保持不变。\n双击画面恢复默认视角并退出跟随。'))
        self.speed=QDoubleSpinBox();self.speed.setRange(.1,50);self.speed.setDecimals(1);self.speed.setSingleStep(.5);self.speed.setValue(float(self.controller.config["default_playback_rate"]));self.speed.setSuffix(tr("× 快放"));self.speed.setKeyboardTracking(False)
        self.speed.setToolTip(tr("仿真时间相对真实时间的倍率：1 为实时，小于 1 为慢放。仅影响播放速度，不改变机器人的运动。"));row.addWidget(self.speed)
        outer.addLayout(row)
        self.description=QLabel(self.controller.scene.description);self.description.setWordWrap(True);self.description.setObjectName("note");outer.addWidget(self.description)
        splitter=QSplitter(Qt.Orientation.Horizontal);outer.addWidget(splitter,1)
        self.tabs=QTabWidget();self.tabs.setMinimumWidth(340);self.tabs.setMaximumWidth(410);splitter.addWidget(self.tabs)
        environment=self.tab(tr("环境"));e=self.controller.environment
        self.build_environment_controls(environment)
        note=QLabel(tr("地面、墙面与锚点构成同一刚体（航天器）。在轨环境中重力关闭，航天器按设定质量随机械臂运动产生反向平移与转动，转动惯量按 config/robot.json 中的等效方体尺寸计算；底部右侧面板显示其相对初始状态的偏移，总览中的虚线框为其初始位置。地面与月面环境中航天器固定，并施加该环境的重力加速度。"));note.setWordWrap(True);note.setObjectName("subtitle");environment.addWidget(note)
        self.outline_box=QCheckBox(tr("显示初始位置虚线框"));self.outline_box.setChecked(True);self.outline_box.toggled.connect(self.outline_changed);environment.addWidget(self.outline_box)
        self.outline_box.setToolTip(tr("在轨时，总览以白色虚线标出航天器的初始位置，虚线与实体之间的间隔即航天器的偏移量。取消勾选后不绘制。"))
        self.section(environment,tr("速度"))
        row=QHBoxLayout();row.addWidget(QLabel(tr("关节最大速度 / °·s⁻¹")));self.speed_limit_field=QDoubleSpinBox();self.speed_limit_field.setRange(.5,60);self.speed_limit_field.setDecimals(1);self.speed_limit_field.setSingleStep(1);self.speed_limit_field.setValue(float(np.rad2deg(self.controller.config.vmax)));row.addWidget(self.speed_limit_field,1);environment.addLayout(row)
        note=QLabel(tr("关节电机的最高转速。对后续规划与手动操控生效，不影响正在执行的运动。顶栏的快放倍率仅改变播放速度。"));note.setWordWrap(True);note.setObjectName("subtitle");environment.addWidget(note);environment.addStretch()
        self.host_mass_field.setKeyboardTracking(False);self.host_mass_field.valueChanged.connect(self.environment_edited)
        self.speed_limit_field.setKeyboardTracking(False);self.speed_limit_field.valueChanged.connect(self.speed_limit_edited)
        self.section(environment,tr("地面 / 墙面尺寸"))
        self.surface_combo=QComboBox();self.surface_combo.currentIndexChanged.connect(self.surface_selected);environment.addWidget(self.surface_combo)
        self.surface_auto=QCheckBox(tr("表面尺寸自动覆盖全部锚点"));self.surface_auto.toggled.connect(lambda _:self.refresh());environment.addWidget(self.surface_auto)
        grid=QGridLayout();self.surface_fields=[];self.surface_labels=[]
        for i,title in enumerate((tr("宽度 / mm"),tr("高度 / mm"))):
            label=QLabel(title);field=QDoubleSpinBox();field.setRange(50,20000);field.setDecimals(0);field.setSingleStep(50);field.setMinimumWidth(80)
            grid.addWidget(label,0,i);grid.addWidget(field,1,i);self.surface_labels.append(label);self.surface_fields.append(field)
        environment.addLayout(grid)
        row=QHBoxLayout();row.addWidget(QLabel(tr("边距 / mm")));self.surface_margin=QDoubleSpinBox();self.surface_margin.setRange(50,2000);self.surface_margin.setDecimals(0);self.surface_margin.setSingleStep(50);row.addWidget(self.surface_margin,1);environment.addLayout(row)
        self.surface_apply=self.button(tr("应用表面尺寸"),self.apply_surface_settings);environment.addWidget(self.surface_apply)
        note=QLabel(tr("宽、高为表面的完整尺寸。自动模式覆盖全部锚点的支撑位置，地面同时覆盖展示牌放置区域；自定义尺寸须保留不小于 50 mm 的支撑边距。尺寸随场景保存。"));note.setWordWrap(True);note.setObjectName("subtitle");environment.addWidget(note)
        self.section(environment,tr("启动设置"))
        row=QHBoxLayout();self.archive_button=self.button(tr("保存当前设置"),self.archive_settings);row.addWidget(self.archive_button)
        self.archive_clear_button=self.button(tr("清除已保存设置"),self.clear_archive);row.addWidget(self.archive_clear_button);environment.addLayout(row)
        self.archive_note=QLabel();self.archive_note.setWordWrap(True);self.archive_note.setObjectName("subtitle");environment.addWidget(self.archive_note)
        posture=self.tab(tr("姿态"));weights=self.controller.posture_weights
        self.section(posture,tr("姿态模式"))
        self.posture_mode=QComboBox();self.fill_posture_modes();self.posture_mode.currentIndexChanged.connect(self.posture_mode_chosen);posture.addWidget(self.posture_mode)
        row=QHBoxLayout();self.posture_save_button=self.button(tr("另存为新配置…"),self.save_posture_dialog);row.addWidget(self.posture_save_button)
        self.posture_default_button=self.button(tr("设为本机默认"),self.set_default_posture);row.addWidget(self.posture_default_button);posture.addLayout(row)
        self.posture_save_button.setToolTip(tr("将当前权重命名保存至 config/postures，提交至仓库后可供他人选用。同名配置将被覆盖；两种内置配置不可覆盖。"))
        self.posture_default_button.setToolTip(tr("将当前配置设为本机启动时的默认配置。仅写入本机 local/settings.json，不纳入仓库。"))
        note=QLabel(tr("同一末端位姿对应多组关节解，规划按下列代价由低到高选取。“平稳”不计基座扰动，倾向无扭转、肘部向外的拱形姿态；“省力”用于地面与月面，另将各关节在重力下的保持力矩计入代价；“少扰动”在轨时将本步之后基座相对初始姿态的偏转计入代价，倾向使基座偏转更小或予以抵消的解，其中部分为扭转姿态。修改任一权重后模式变为“自定义”。对后续规划生效。"));note.setWordWrap(True);note.setObjectName("subtitle");posture.addWidget(note)
        self.section(posture,tr("机械臂姿态权重"))
        grid=QGridLayout();self.posture_fields={}
        rows=(("twist",tr("中段扭转"),tr("中段滚转角的代价，单位每 rad²。权重越大，越避免中段扭转。"),1000,2,.5),
              ("range",tr("关节余量"),tr("关节偏离行程中点的代价，接近限位时无界增长。"),1000,2,.5),
              ("lift",tr("肘部抬离"),tr("肘部远离两端锚定表面的收益，单位每米。权重越大，肘部越向外。"),1000,1,1),
              ("travel",tr("关节转角"),tr("各关节相对当前姿态转角的代价，单位每 rad²。"),1000,2,.5),
              ("sweep",tr("扫掠距离"),tr("机械臂在空间中扫掠距离的代价，单位每 m²。权重越大，越避免大范围扫掠。"),1000,2,.5),
              ("load",tr("重力负载"),tr("有重力时各关节保持姿态所需力矩的代价，按占力矩上限比例的平方计。权重越大，越选取关节受力小的姿态；在轨时此项为零。"),1000,1,5))
        for row,(key,title,tip,top,decimals,step) in enumerate(rows):
            field=QDoubleSpinBox();field.setRange(0,top);field.setDecimals(decimals);field.setSingleStep(step);field.setValue(getattr(weights,key));field.setToolTip(tip)
            # Two to a row, each under its name.
            label=QLabel(title);label.setToolTip(tip);grid.addWidget(label,row//2*2,row%2);grid.addWidget(field,row//2*2+1,row%2);self.posture_fields[key]=field
        for column in range(2):grid.setColumnStretch(column,1)
        posture.addLayout(grid)
        self.section(posture,tr("基座扰动权重（在轨时生效）"))
        grid=QGridLayout();self.disturb_fields=[]
        for row,(title,tip) in enumerate(((tr("滚转 · X"),tr("基座相对初始姿态绕自身 X 轴偏转的代价，单位每 rad²。")),(tr("俯仰 · Y"),tr("基座相对初始姿态绕自身 Y 轴偏转的代价，单位每 rad²。")),(tr("偏航 · Z"),tr("基座相对初始姿态绕自身 Z 轴偏转的代价，单位每 rad²。")))):
            field=QDoubleSpinBox();field.setRange(0,1e8);field.setDecimals(0);field.setSingleStep(10000);field.setMinimumWidth(70);field.setValue(weights.disturb[row]);field.setToolTip(tr("{tip}三轴为场景坐标系的轴，与底部偏移面板的 X、Y、Z 一致。权重为 100000 时，1° 偏转的代价约等于 150° 中段扭转。",tip=tip))
            label=QLabel(title);label.setToolTip(field.toolTip());grid.addWidget(label,0,row);grid.addWidget(field,1,row);self.disturb_fields.append(field)
        for column in range(3):grid.setColumnStretch(column,1)
        posture.addLayout(grid)
        for field in (*self.posture_fields.values(),*self.disturb_fields):
            field.setKeyboardTracking(False);field.valueChanged.connect(self.posture_weights_edited)
        self.section(posture,tr("基座回正"))
        self.restore_button=self.button(tr("回正基座姿态"),self.restore_host,"primary");posture.addWidget(self.restore_button)
        self.restore_button.setToolTip(tr("仅在轨时可用。机械臂保持当前支撑，原地执行若干回环动作：每次回环结束时机械臂回到原姿态，基座偏转相应减小，直至偏转小于 0.02°。\n基座位移中由偏转引起的部分随之消除；由机器人相对起点的位置变化引起的部分取决于质心守恒，须待机器人返回起点后方可消除。"))
        note=QLabel(tr("在轨且单端支撑时可用。机械臂原地执行回环动作，使基座回到初始姿态；结束时机械臂回到原姿态。"));note.setWordWrap(True);note.setObjectName("subtitle");posture.addWidget(note);posture.addStretch()
        control=self.tab(tr("操控"))
        self.object_mode=QComboBox();self.object_mode.addItems([tr("编辑对象：活动端目标"),tr("编辑对象：所选锚点")]);self.object_mode.currentIndexChanged.connect(self.mode_changed);control.addWidget(self.object_mode)
        row=QHBoxLayout();self.reference=QComboBox();self.reference.addItems([tr("参考系：场景"),tr("参考系：支撑端")]);self.reference.currentIndexChanged.connect(self.reference_changed);row.addWidget(self.reference)
        self.gizmo_mode=QComboBox();self.gizmo_mode.addItems([tr("拖拽模式：平移"),tr("拖拽模式：旋转")]);self.gizmo_mode.currentIndexChanged.connect(self.mode_changed);row.addWidget(self.gizmo_mode);control.addLayout(row)
        self.handle_frame=QComboBox();self.handle_frame.addItems([tr("拖拽坐标轴：随活动端"),tr("拖拽坐标轴：场景")]);self.handle_frame.currentIndexChanged.connect(self.mode_changed);control.addWidget(self.handle_frame)
        self.handle_frame.setToolTip(tr("画面中的坐标轴与转环沿哪一组轴线：随活动端时三轴固定于被带动的活动端或锚点并随之转动，绕某轴连续转动不受其余两轴姿态影响；场景时三轴固定于场景坐标系。Ctrl 加方向键的旋转所绕的轴与此一致。"))
        grid=QGridLayout();self.inputs=[]
        for i,text in enumerate(["X / mm","Y / mm","Z / mm","Rx / °","Ry / °","Rz / °"]):
            field=QDoubleSpinBox();field.setRange(-10000 if i<3 else -180,10000 if i<3 else 180);field.setDecimals(2);field.setSingleStep(10 if i<3 else 5);field.setKeyboardTracking(False);field.setMinimumWidth(70);field.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed);field.valueChanged.connect(self.input_changed)
            field.setToolTip(tr('{axis}；可直接输入、使用上下键或滚轮调整',axis=text))
            grid.addWidget(QLabel(text),(i//3)*2,i%3);grid.addWidget(field,(i//3)*2+1,i%3);self.inputs.append(field)
        for col in range(3):grid.setColumnStretch(col,1)
        control.addLayout(grid)
        self.live_box=QCheckBox(tr("实时跟随目标"));self.live_box.setChecked(True);control.addWidget(self.live_box)
        self.keyboard_box=QCheckBox(tr("启用按键控制"));self.keyboard_box.setChecked(True);self.keyboard_box.toggled.connect(self.clear_keyboard);control.addWidget(self.keyboard_box)
        tip=QLabel(tr("W/S、A/D、Q/E：沿前后、左右、上下移动视角。\nShift + 上述按键：按画面方向移动活动端；前后、左右沿场景水平面，上下沿其法向。\nCtrl + 上述按键：旋转活动端；按住时画面标出各键对应的转向。\nAlt：叠加微调，速度为 1/5。\n输入框获得焦点时不响应按键；右键仍可旋转视角。"));tip.setObjectName("subtitle");tip.setWordWrap(True);control.addWidget(tip)
        tip.hide();self.keyboard_box.setToolTip(tip.text())
        self.build_device_controls(control)
        self.orientation=QCheckBox(tr("规划时约束末端朝向"));self.orientation.setChecked(True);control.addWidget(self.orientation)
        row=QHBoxLayout();self.current_button=self.button(tr("目标置于活动端"),self.copy_current);row.addWidget(self.current_button);self.to_anchor_button=self.button(tr("目标置于所选锚点"),self.target_anchor);row.addWidget(self.to_anchor_button);control.addLayout(row)
        self.go_anchor_button=self.button(tr("前往所选锚点并对接"),self.go_to_anchor,"primary");control.addWidget(self.go_anchor_button)
        row=QHBoxLayout();self.plan_button=self.button(tr("规划路径"),self.start_plan,"primary");row.addWidget(self.plan_button)
        self.execute_button=self.button(tr("执行路径"),self.execute_plan);row.addWidget(self.execute_button);control.addLayout(row)
        self.plan_info=HudText();self.plan_info.setObjectName("subtitle");control.addWidget(self.plan_info)
        self.dock_label=GpuText(color="#d6e5ed",pixel_size=13,bg=(7,17,29,176));control.addWidget(self.dock_label)
        self.transfer_button=self.button(tr("锁紧并交接支撑"),self.transfer);control.addWidget(self.transfer_button)
        self.prop_button=self.button(tr("取展示牌"),self.toggle_prop);control.addWidget(self.prop_button)
        row=QHBoxLayout();self.resume_button=self.button(tr("解除保持"),self.resume);row.addWidget(self.resume_button);self.reset_button=self.button(tr("复位场景"),self.reset_scene);row.addWidget(self.reset_button);control.addLayout(row);control.addStretch()
        editor=self.tab(tr("锚点 / 路线"))
        self.section(editor,tr("场景锚点"))
        self.anchor_list=QListWidget();self.anchor_list.setMaximumHeight(190);self.anchor_list.currentItemChanged.connect(self.anchor_item_changed);editor.addWidget(self.anchor_list)
        row=QHBoxLayout();self.add_anchor_button=self.button(tr("添加锚点"),self.add_anchor);row.addWidget(self.add_anchor_button);self.delete_anchor_button=self.button(tr("删除所选"),self.delete_anchor);row.addWidget(self.delete_anchor_button);editor.addLayout(row)
        editor.addWidget(self.button(tr("编辑所选锚点位姿"),lambda:self.edit_selected_anchor()))
        self.go_anchor_editor_button=self.button(tr("前往所选锚点并对接"),self.go_to_anchor,"primary");editor.addWidget(self.go_anchor_editor_button)
        note=QLabel(tr("点击锚点以选中；在操控页将编辑对象切换为锚点后，可拖拽或按键调整其位姿。修改当前支撑锚点将复位仿真姿态。"));note.setWordWrap(True);note.setObjectName("subtitle");editor.addWidget(note)
        self.section(editor,tr("行走路线（可拖动排序，锚点可重复）"))
        self.route_list=QListWidget();self.route_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove);self.route_list.setMaximumHeight(180);self.route_list.model().rowsMoved.connect(self.route_changed);editor.addWidget(self.route_list)
        row=QHBoxLayout();self.route_add_button=self.button(tr("追加所选锚点"),self.route_add);row.addWidget(self.route_add_button);self.route_remove_button=self.button(tr("移除所选路线项"),self.route_remove);row.addWidget(self.route_remove_button);editor.addLayout(row)
        row=QHBoxLayout();self.save_button=self.button(tr("另存为新场景…"),self.save_dialog);row.addWidget(self.save_button);self.import_button=self.button(tr("导入场景…"),self.import_dialog);row.addWidget(self.import_button);editor.addLayout(row)
        self.save_info=QLabel(tr("内置场景不会被覆盖；自定义场景以 JSON 文件保存。"));self.save_info.setWordWrap(True);self.save_info.setObjectName("subtitle");editor.addWidget(self.save_info)
        editor.addStretch()
        data_tab=self.tab(tr("录制 / 说明"))
        self.record_button=self.button(tr("开始录制"),self.toggle_record,"primary");data_tab.addWidget(self.record_button)
        self.build_record_controls(data_tab)
        self.record_label=QLabel(tr("同步记录总览图像、活动端相机图像与机器人状态，三者共用采样时间。支撑交接后，相机自动切换至新的活动端。"));self.record_label.setWordWrap(True);data_tab.addWidget(self.record_label)
        data_tab.addWidget(self.button(tr("打开输出文件夹"),lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(ROOT/"outputs")))))
        self.build_review_controls(data_tab)
        self.section(data_tab,tr("仿真适用范围"))
        info=QLabel(tr("机器人采用 MuJoCo 动力学；锚点按场景坐标与对接门控建立固定约束，夹持滑移与真实承载尚未验证。\n\n展示牌为随末端运动的视觉道具，未计入载荷动力学。\n\n全部数据标记为仿真数据，末端相机图像与状态共用同一仿真时间戳。"));info.setWordWrap(True);info.setObjectName("subtitle");data_tab.addWidget(info);data_tab.addStretch()
        # What the robot is given to do, who drives it, and how the scene is measured each have a page of their own.
        tasks=self.tab(tr("任务"))
        self.build_task_page(tasks);tasks.addStretch()
        policy=self.tab(tr("策略"));self.build_policy_controls(policy);policy.addStretch()
        calibration=self.tab(tr("标定"));self.build_calibration_controls(calibration);calibration.addStretch()
        library=self.tab(tr("资源"));self.build_library_controls(library)
        self.build_data_page(self.tab(tr("数据")));self.build_evaluation_page(self.tab(tr("评测")));self.build_state_page(self.tab(tr("状态")))
        # A choice with a long name is cut short in its box, not let widen the page past the panel.
        for box in self.tabs.findChildren(QComboBox):
            box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon);box.setMinimumContentsLength(8)
        right=QWidget();content=QVBoxLayout(right);content.setContentsMargins(5,0,0,0);content.setSpacing(7);splitter.addWidget(right);splitter.setStretchFactor(1,1)
        self.canvas=SceneCanvas(self.view,self.controller);self.canvas.pose_edited.connect(self.pose_edited);self.canvas.anchor_selected.connect(self.select_anchor)
        self.canvas.observer_manipulated.connect(self.observer_manipulated);content.addWidget(self.canvas,3)
        self.metrics=GpuText(color="#ecf6fb",pixel_size=13,bg=(7,17,29,176),pad_y=2);self.metrics.setObjectName("metric");content.addWidget(self.metrics)
        bottom=QHBoxLayout();eye_box=QVBoxLayout();self.eye_title=QLabel(tr("活动末端 B · 第一视角"));self.eye_title.setObjectName("section");eye_box.addWidget(self.eye_title)
        self.eye=EyeCanvas();self.eye.setMinimumSize(240,140);self.eye.setMaximumHeight(220);self.canvas.eye=self.eye;eye_box.addWidget(self.eye,1);bottom.addLayout(eye_box,1)
        status_box=QVBoxLayout();self.status=HudText();self.status.setObjectName("status");status_box.addWidget(self.status)
        self.planning_metrics=HudText();self.planning_metrics.setObjectName('subtitle');status_box.addWidget(self.planning_metrics)
        self.logs=QPlainTextEdit();self.logs.setReadOnly(True);self.logs.setMaximumBlockCount(220);self.logs.setMaximumHeight(145);status_box.addWidget(self.logs,1);bottom.addLayout(status_box,2);content.addLayout(bottom,1)
        self.footer=GpuText(color="#8da9bb",pixel_size=12,wrap=False,align=Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter);self.footer.setObjectName("subtitle");outer.addWidget(self.footer)
        splitter.setStretchFactor(0,0);splitter.setSizes([390,1100])
        self.reset_planning_info();install_hud(self)

    def environment_edited(self,*_):
        if self._building:return
        try:
            if self.host_mass_field.value()!=self.controller.environment["host_mass_kg"]:
                self.controller.set_environment(host_mass_kg=self.host_mass_field.value())
                self.log("环境："+self.environment_text())
        except Exception as exc:self.error(exc)
        self.refresh()

    def fill_posture_modes(self):
        """List the configurations by name, marking this machine's default; the last entry names weights set by hand."""
        default=self.local.default_posture if self.local is not None else None
        self.posture_mode.blockSignals(True);self.posture_mode.clear()
        for name in self.posture_modes:self.posture_mode.addItem(tr("{name}（本机默认）",name=tr(name)) if name==default else tr(name),name)
        self.posture_mode.addItem(tr("自定义"),None);self.posture_mode.blockSignals(False)

    def posture_mode_chosen(self,index):
        name=self.posture_mode.itemData(index)
        if self._building or name is None:return
        self.show_posture_weights(self.posture_modes[name]);self.posture_weights_edited()

    def show_posture_weights(self,weights):
        self._building=True
        try:
            for key,field in self.posture_fields.items():field.setValue(getattr(weights,key))
            for field,value in zip(self.disturb_fields,weights.disturb):field.setValue(value)
            # The mode's own name where the weights are one's; this machine's default first, should two be alike.
            default=self.local.default_posture if self.local is not None else None
            names=[name for name,mode in self.posture_modes.items() if mode==weights]
            name=default if default in names else names[0] if names else None
            self.posture_mode.setCurrentIndex(self.posture_mode.findData(name))
        finally:self._building=False

    def save_posture_dialog(self):
        name,accepted=QInputDialog.getText(self,tr("另存为新配置"),tr("配置名称"))
        if accepted:self.save_posture_as(name)

    def save_posture_as(self,name):
        try:
            path=save_posture(name,self.controller.posture_weights)
            self.posture_modes=posture_modes();self.fill_posture_modes();self.posture_mode.setCurrentIndex(self.posture_mode.findData(str(name).strip()))
            self.log(f"姿态配置已保存：{path.relative_to(ROOT)}，提交至仓库后可共享")
        except Exception as exc:self.error(exc)
        self.refresh()

    def set_default_posture(self):
        try:
            name=self.posture_mode.currentData()
            if self.local is None or name is None:raise Refused(N_("请先选中或保存一个姿态配置"))
            self.local.default_posture=name;self.local.save()
            self.fill_posture_modes();self.posture_mode.setCurrentIndex(self.posture_mode.findData(name))
            self.log(f"本机默认姿态配置：{name}")
        except Exception as exc:self.error(exc)
        self.refresh()

    def archived_widgets(self):
        """Every setting on the window that an archive keeps, by name.

        The posture weights are not among them: which posture configuration this
        machine starts with is its default posture, set on the posture page.
        """
        return {"loop":self.loop_box,"follow":self.follow_box,"playback_rate":self.speed,
                "host_mass_kg":self.host_mass_field,"initial_outline":self.outline_box,"velocity_limit_deg_s":self.speed_limit_field,
                "object_mode":self.object_mode,"reference":self.reference,"gizmo_mode":self.gizmo_mode,"handle_frame":self.handle_frame,
                "live":self.live_box,"keyboard":self.keyboard_box,"assist":self.assist_box,"orientation":self.orientation}

    @staticmethod
    def _archived_path(path):
        resolved=Path(path).resolve();root=ROOT.resolve()
        return resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else str(resolved)

    @staticmethod
    def _resolve_archived(saved):
        if not saved:return None
        path=Path(saved)
        return path if path.is_absolute() else ROOT/path

    def archive_settings(self):
        try:
            if self.local is None:raise Refused(N_("当前运行不使用本机设置"))
            def value(widget):
                return widget.isChecked() if isinstance(widget,QCheckBox) else widget.currentIndex() if isinstance(widget,QComboBox) else widget.value()
            self.local.archive={"robot":self._archived_path(self.robot_path),
                                "scene":self._archived_path(self.scene_combo.currentData()),
                                "page":self.tabs.currentIndex(),
                                "collapsed":[panel.collapsed for panel in self.hud.panels],
                                "values":{name:value(widget) for name,widget in self.archived_widgets().items()}}
            where=self.local.path.resolve().relative_to(ROOT.resolve()) if self.local.path.resolve().is_relative_to(ROOT.resolve()) else self.local.path
            self.local.save();self.log(f"已保存当前设置：{where}，下次启动时恢复")
        except Exception as exc:self.error(exc)
        self.refresh()

    def clear_archive(self):
        try:
            if self.local is None or self.local.archive is None:raise Refused(N_("尚无已保存的设置"))
            self.local.archive=None;self.local.save();self.log("已清除保存的设置，下次启动使用默认设置")
        except Exception as exc:self.error(exc)
        self.refresh()

    def restore_local(self):
        """At start-up: this machine's default posture, and its archived settings for everything else."""
        local=self.local
        if local.default_posture in self.posture_modes:
            self.show_posture_weights(self.posture_modes[local.default_posture]);self.posture_weights_edited()
        # A machine that has kept no settings opens on the robot now being built, not on the one the scenes and the checks were made with.
        archive=local.archive or {}
        robot_path=self._resolve_archived(archive.get("robot")) if archive else catalog.CURRENT
        scene_path=self._resolve_archived(archive.get("scene"))
        target_robot=robot_path if robot_path is not None and robot_path.is_file() else self.robot_path
        target_scene=scene_path if scene_path is not None and scene_path.is_file() else Path(self.scene_combo.currentData())
        need_robot=target_robot.resolve()!=self.controller.config.path.resolve()
        need_scene=target_scene.resolve()!=Path(self.scene_combo.currentData()).resolve()
        if need_robot or need_scene:
            previous_robot=self.robot_path;self.robot_path=target_robot;self._scene_cache.clear()
            try:
                scene=load_scene(target_scene)
                self.replace_scene(scene)
            except Exception as exc:
                self.robot_path=previous_robot;self.fill_robots();self.error(f"未能恢复已保存的机器人型号或场景：{exc}")
            else:
                combo_idx=next((i for i in range(self.scene_combo.count()) if Path(self.scene_combo.itemData(i)).resolve()==target_scene.resolve()),-1)
                self.scene_combo.blockSignals(True)
                if combo_idx<0:
                    self.scene_combo.addItem(scene.name,str(target_scene));combo_idx=self.scene_combo.count()-1
                self.scene_combo.setCurrentIndex(combo_idx)
                self.scene_combo.blockSignals(False)
                self.fill_robots()
        if not archive:return
        # Related fields are set together and applied once, as if edited in one go.
        widgets=self.archived_widgets();self._building=True
        try:
            for name,value in archive.get("values",{}).items():
                widget=widgets.get(name)
                if widget is None:continue
                if isinstance(widget,QCheckBox):widget.setChecked(bool(value))
                elif isinstance(widget,QComboBox):widget.setCurrentIndex(int(value))
                else:widget.setValue(float(value))
        finally:self._building=False
        self.environment_edited();self.speed_limit_edited();self.posture_weights_edited()
        self.loop_changed(self.loop_box.isChecked());self.follow_changed(self.follow_box.isChecked());self.outline_changed();self.reference_changed();self.mode_changed();self.clear_keyboard()
        self.tabs.setCurrentIndex(int(archive.get("page",self.tabs.currentIndex())))
        for panel,collapsed in zip(self.hud.panels,archive.get("collapsed",[])):
            if panel.collapsed!=bool(collapsed) and not panel.collapse.isHidden():panel.toggle()
        self.log("已恢复本机保存的设置")

    def posture_weights_edited(self,*_):
        if self._building:return
        try:
            weights=Weights(**{key:field.value() for key,field in self.posture_fields.items()},disturb=tuple(field.value() for field in self.disturb_fields))
            self.controller.set_posture_weights(weights);self.show_posture_weights(weights)
            # A plan already made was chosen under the old weights; make a new one.
            self._plan=None;self._token+=1
            name=self.posture_mode.currentData() or N_("自定义")
            self.log(f"姿态权重（{name}）：扭转 {weights.twist:g} · 余量 {weights.range:g} · 抬离 {weights.lift:g} · 转角 {weights.travel:g} · 扫掠 {weights.sweep:g} · 扰动 滚转 {weights.disturb[0]:g} / 俯仰 {weights.disturb[1]:g} / 偏航 {weights.disturb[2]:g}")
        except Exception as exc:self.error(exc)
        self.refresh()

    def speed_limit_edited(self,*_):
        if self._building:return
        try:
            self.controller.set_speed_limit(self.speed_limit_field.value())
            # A plan already made keeps the speed it was made with; make a new one.
            self._plan=None;self._token+=1
            self.log(f"关节最大速度 {self.speed_limit_field.value():.1f} °/s，对之后的规划生效")
        except Exception as exc:self.error(exc)
        self.refresh()

    def environment_text(self):
        """The environment in one line, in Chinese as the event log keeps it; tr(...) shows it, finding its parts again."""
        e=self.controller.environment;name=self.controller.surroundings()["name"]
        base=N_("自由漂浮 {mass:.0f} kg").format(mass=e['host_mass_kg']) if e["floating_base"] else N_("基座固定")
        if e["microgravity"]:return N_("{name} · 微重力 · {base}").format(name=name,base=base)
        return N_("{name} · 重力 {gravity:.2f} m/s² · {base}").format(name=name,gravity=e['gravity_m_s2'],base=base)

    def reset_planning_info(self):
        self._last_planning_stats={}
        self.planning_metrics.setText(tr('规划耗时 -s\n{counts}',counts=tr(self.planning_counts({}))));self.planning_metrics.setToolTip('')
        self.plan_info.setText(tr('左键拖动彩色坐标轴以平移或旋转目标。\n{counts}',counts=tr(self.planning_counts({}))));self.plan_info.setToolTip('')

    def log(self,text):
        """Add a line to the event log: kept as it was said, shown in the language in use."""
        stamp=f"[{self.controller.physics.data.time:6.2f}s] ";text=str(text)
        self._log_lines.append((stamp,text));self.logs.appendPlainText(stamp+tr(text))

    def show_log(self):
        """Write the event log out again, in the language now in use."""
        self.logs.setPlainText("\n".join(stamp+tr(text) for stamp,text in self._log_lines));self.logs.moveCursor(QTextCursor.MoveOperation.End)

    def error(self,error):
        message=str(error);shown=tr(message)
        self.plan_info.setText(shown)
        if getattr(self,"hud",None) is not None:self.hud.notify(shown)
        if message!=self._last_error:self.log(message);self._last_error=message

    def show_pose(self,pose):
        if self.object_mode.currentIndex()==0 and self.reference.currentIndex()==1:
            pose=inverse(self.controller.anchor) @ pose
        self._writing=True
        for widget,value in zip(self.inputs,pose_values(pose)):widget.setValue(float(value))
        self._writing=False

    def displayed_pose(self):
        pose=pose_from_values([w.value() for w in self.inputs])
        return self.controller.anchor @ pose if self.object_mode.currentIndex()==0 and self.reference.currentIndex()==1 else pose

    def mode_changed(self,*_):
        if self._building:return
        if self.controller.phase=="JOGGING":self.controller.submit(Stop("panel","切换编辑对象"));self.controller.submit(Resume("panel")).require()  # i18n: keep
        self._live_pending=None
        self.canvas.object_mode="anchor" if self.object_mode.currentIndex()==1 else "target"
        self.canvas.manipulation="rotate" if self.gizmo_mode.currentIndex()==1 else "translate"
        self.canvas.handle_frame="scene" if self.handle_frame.currentIndex()==1 else "end"
        self.reference.setEnabled(self.object_mode.currentIndex()==0)
        self.show_pose(self.canvas.pose());self.canvas.update()

    def reference_changed(self,*_):
        if not self._building:self.show_pose(self.canvas.pose())

    def copy_current(self):
        if self.object_mode.currentIndex()!=0:self.object_mode.setCurrentIndex(0)
        self.apply_pose(self.controller.physics.tcp(self.controller.free_end))

    def target_anchor(self):
        if self.controller.phase=="JOGGING":self.controller.submit(Stop("panel","切换锚点目标"));self.controller.submit(Resume("panel")).require()  # i18n: keep
        self.object_mode.setCurrentIndex(0)
        self.select_anchor(self.canvas.selected_anchor)

    def select_anchor(self,anchor_id):
        try:
            if self.controller.phase=="JOGGING":self.controller.submit(Stop("panel","选择锚点"));self.controller.submit(Resume("panel")).require()  # i18n: keep
            if self._busy or self.occupied:return
            self.controller.select_anchor(anchor_id);self.canvas.selected_anchor=anchor_id
            self._live_pending=None;self._plan=None;self._token+=1
            self.show_pose(self.canvas.pose())
            self._syncing_lists=True
            for i in range(self.anchor_list.count()):
                if self.anchor_list.item(i).data(Qt.ItemDataRole.UserRole)==anchor_id:self.anchor_list.setCurrentRow(i)
            self._syncing_lists=False
            self.canvas.update();self.refresh()
        except Exception as exc:self.error(exc)

    def anchor_item_changed(self,current,previous):
        if current and not self._syncing_lists:self.select_anchor(current.data(Qt.ItemDataRole.UserRole))

    def sync_lists(self):
        self._syncing_lists=True;self.anchor_list.clear();self.route_list.clear()
        c=self.controller;occupied={c.anchor_ids[e] for e,a in c.attached.items() if a}
        for a in c.scene.anchors:
            label=tr("{name}  [支撑]",name=a.name) if a.id in occupied else a.name
            item=QListWidgetItem(label if a.surveyed else tr("{name}  [未标定]",name=label));item.setData(Qt.ItemDataRole.UserRole,a.id);self.anchor_list.addItem(item)
            if a.id==self.canvas.selected_anchor:self.anchor_list.setCurrentItem(item)
        for aid in c.scene.route:
            item=QListWidgetItem(c.scene.anchor(aid).name);item.setData(Qt.ItemDataRole.UserRole,aid);self.route_list.addItem(item)
        self._syncing_lists=False
        self.sync_surface_controls()

    def sync_surface_controls(self):
        key=self.surface_combo.currentData();layout=surface_layout(self.controller.scene)
        choices=[(name,surface["name"]) for name,surface in layout.items() if surface["visible"]]
        self.surface_combo.blockSignals(True);self.surface_combo.clear()
        for name,label in choices:self.surface_combo.addItem(tr(label),name)
        index=self.surface_combo.findData(key)
        self.surface_combo.setCurrentIndex(max(0,index));self.surface_combo.blockSignals(False)
        self.surface_selected()

    def surface_selected(self,*_):
        key=self.surface_combo.currentData()
        if key is None:return
        scene=self.controller.scene;surface=surface_layout(scene)[key]
        self.surface_auto.blockSignals(True);self.surface_auto.setChecked("size_m" not in scene.surfaces.get(key,{}));self.surface_auto.blockSignals(False)
        for field,value,minimum in zip(self.surface_fields,surface["size_m"],surface["minimum_size_m"]):
            field.setMinimum(float(np.ceil(minimum*1000)));field.setValue(value*1000)
        self.surface_labels[1].setText(tr("深度 / mm") if key=="ground" else tr("高度 / mm"))
        self.surface_margin.setValue(scene.surfaces.get("margin_m",DEFAULT_MARGIN_M)*1000)
        self.refresh()

    def apply_surface_settings(self):
        try:
            if self._busy or self.occupied or self.controller.phase not in ("IDLE","HELD"):raise Refused(N_("请先停止当前运动，再调整表面尺寸"))
            key=self.surface_combo.currentData()
            if key is None:return
            scene=self.controller.scene.clone();scene.surfaces["margin_m"]=self.surface_margin.value()/1000
            if self.surface_auto.isChecked():scene.surfaces.pop(key,None)
            else:scene.surfaces[key]={"size_m":[field.value()/1000 for field in self.surface_fields]}
            scene.__post_init__();self.replace_scene(scene,preserve_view=True)
            self.log("已应用矩形表面尺寸并复位仿真；可另存场景保留尺寸。")
        except Exception as exc:self.error(exc)

    def edit_selected_anchor(self):
        self.tabs.setCurrentIndex(self.CONTROL_PAGE);self.object_mode.setCurrentIndex(1);self.canvas.setFocus()

    def add_anchor(self):
        try:
            pose=self.controller.scene.anchor(self.canvas.selected_anchor).pose.copy();pose[:3,3]+=[.25,0,0]
            a=self.controller.add_anchor(pose);self.canvas.selected_anchor=a.id;self.controller.selected_anchor_id=a.id
            self.sync_lists();self.edit_selected_anchor();self.show_pose(a.pose);self._token+=1
        except Exception as exc:self.error(exc)

    def delete_anchor(self):
        try:
            self.controller.remove_anchor(self.canvas.selected_anchor);self.canvas.selected_anchor=self.controller.selected_anchor_id
            self.sync_lists();self.show_pose(self.canvas.pose());self._token+=1
        except Exception as exc:self.error(exc)

    def route_add(self):
        c=self.controller;c.scene.route.append(self.canvas.selected_anchor);self.sync_lists()

    def route_remove(self):
        index=self.route_list.currentRow()
        if index>=0:self.controller.scene.route.pop(index);self.sync_lists()

    def route_changed(self,*_):
        if not self._syncing_lists:self.controller.scene.route=[self.route_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.route_list.count())]

    def loop_changed(self,checked):
        if self._building:return
        self.runner.loop=bool(checked)
        self.controller.scene.loop=bool(checked)

    def save_scene_to(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        scene=self.controller.scene.clone();scene.name=path.stem;scene.id="user_"+uuid.uuid4().hex[:10];scene.loop=self.loop_box.isChecked();scene.save(path)
        self.save_info.setText(tr("已保存：{path}",path=str(path)));self.log("场景已保存，内容包括锚点位姿、障碍物与路线。")
        return path

    def save_dialog(self):
        folder=ROOT/"scenes"/"user";folder.mkdir(exist_ok=True)
        path,_=QFileDialog.getSaveFileName(self,tr("另存为新的场景"),str(folder/"我的场景.json"),"WormLab scene (*.json)")  # i18n: keep
        if path:
            self.save_scene_to(path);scene=load_scene(path);self.scene_combo.addItem(scene.name,path)

    def import_dialog(self):
        path,_=QFileDialog.getOpenFileName(self,tr("导入场景"),str(ROOT/"scenes"),"WormLab scene (*.json)")
        if path:
            try:
                scene=load_scene(path);self.scene_combo.addItem(scene.name,path);self.scene_combo.setCurrentIndex(self.scene_combo.count()-1)
            except Exception as exc:self.error(exc)

    def change_scene(self,index):
        if self._building:return
        try:
            path=self.scene_combo.itemData(index);source=load_scene(path,config=self.robot_config())
            self._scene_cache[self.controller.scene.id]=self.controller.scene.clone()
            scene=self._scene_cache.get(source.id,source)
            self.replace_scene(scene)
            self.log("已载入场景："+scene.name);self.refresh()
        except Exception as exc:self.error(exc)

    def replace_scene(self,scene,*,preserve_view=False):
        self.leave_review();self._history.clear();self._held=False;self.episode=None
        # A scene opens in the place it is in: its gravity and its footing come with it, and a spacecraft has its own mass.
        config=self.robot_config()
        replacement=Controller(config,self.standing(scene,config));replacement.config.vmax=self.controller.config.vmax
        replacement.posture_weights=self.controller.posture_weights;replacement.assist_on=self.controller.assist_on
        self.install(replacement,preserve_view=preserve_view)

    def end_camera(self,end):
        """What the camera of an end sees, for whoever the controller shows it to: RGB, calibration and metric depth."""
        picture,depth=self.view.render_first_person_rgbd(end)
        return picture,self.view.first_person_calibration(end,status=self.view.eye_status[end]),depth

    def install(self,replacement,*,preserve_view=False):
        """Put another controller in the window's hands, with a view of its own: a new scene, or a recorded episode to look back over."""
        scene=replacement.scene;environment=replacement.environment
        replacement_view=View(replacement.physics,1100,680)
        if preserve_view:
            replacement_view.camera.lookat[:]=self.view.camera.lookat
            for key in ("distance","azimuth","elevation"):setattr(replacement_view.camera,key,getattr(self.view.camera,key))
            replacement_view._follow_distance=self.view.camera.distance
            replacement_view._distance_chosen=True
        if self.recorder:self.end_record()
        self.cancel_worker();self.runner.stop();self.view.close()
        self.controller=replacement;self.view=replacement_view;self.runner=RouteRunner(self.controller);self.controller.camera=self.end_camera
        building,self._building=self._building,True
        try:
            self.host_mass_field.setValue(environment["host_mass_kg"]);self.sync_environment_controls()
        finally:self._building=building
        self.view.follow_enabled=self.follow_box.isChecked()
        self.canvas.controller=self.controller;self.canvas.view=self.view;self.canvas.selected_anchor=self.controller.selected_anchor_id
        self._plan=None;self._live_pending=None;self._keys.clear();self._last_events=0;self._accumulator=0
        self._last_eye_status=-float("inf");self._last_eye_end=None
        self.object_mode.setCurrentIndex(0);self.loop_box.setChecked(scene.loop)
        self.description.setText(scene.description);self.scene_combo.setToolTip(scene.description);self.sync_lists();self.show_pose(self.controller.target)
        self.reset_planning_info();self.refresh()

    def reset_scene(self):
        self.leave_review();self._history.clear();self._held=False
        if self.recorder:self.end_record()
        self.cancel_worker();self.runner.stop();self.controller.reset();self._plan=None;self._live_pending=None;self._keys.clear()
        self._last_eye_status=-float("inf");self._last_eye_end=None
        self.canvas.selected_anchor=self.controller.selected_anchor_id;self._last_events=len(self.controller.events)
        self.reset_planning_info()
        self.sync_lists();self.show_pose(self.canvas.pose());self.refresh()

    def follow_changed(self,enabled):
        self.view.follow_enabled=bool(enabled)

    def outline_changed(self,*_):
        """Draw the dashed outline of where the host first stood, or leave it out."""
        canvas=getattr(self,"canvas",None)
        if canvas is not None:
            canvas.show_initial_host=self.outline_box.isChecked();canvas.update()

    def observer_manipulated(self,kind):
        self.view.cancel_reset()
        # Moving, turning and zooming the view all keep following; only putting the view back where it started lets go.
        if kind=='reset' and self.follow_box.isChecked():self.follow_box.setChecked(False)

    def stop_all(self):
        self.leave_review();self._held=False;was_planning=self._busy
        self.cancel_worker();self.runner.stop();self._live_pending=None;self._plan=None;self._keys.clear();self._policy_wait=None;self.controller.submit(Stop("panel"));self.refresh()
        self.controller.set_target(self.controller.physics.tcp(self.controller.free_end))
        self.show_pose(self.canvas.pose());self.plan_info.setText(tr("已停止并取消原有规划；解除保持后可重新设定目标。"))
        if was_planning:self.planning_metrics.setText(tr('规划已取消（停止前已显示的统计）\n{counts}',counts=tr(self.planning_counts(self._last_planning_stats))))

    def resume(self):
        try:self.controller.submit(Resume("panel")).require();self.copy_current();self.refresh()
        except Exception as exc:self.error(exc)

    def start_record(self, output=None, operator=None):
        """Start recording. ``operator`` says who drives; the name written on the recording page where not given."""
        if self.episode is not None:raise Refused(N_("回看片段期间不可录制，请先结束回看"))
        self.recorder=WindowRecorder(self.controller.config,task=self.controller.scene.name,output=output,replace=output is not None,operator=operator or self.record_operator.text().strip() or None)
        self.controller.scene.save(self.recorder.path/"scene.json")
        self._record_event_start=len(self.controller.events);self._last_record=-1
        self.record_button.setText(tr("结束录制并校验"));self.log("开始录制："+self.recorder.path.name)

    def toggle_record(self):
        if self.recorder:self.end_record()
        else:
            try:self.start_record()
            except Refused as refusal:self.error(refusal)

    def end_record(self, *, wait=False, outcome="unlabelled"):
        """End the recording. ``outcome`` says whether what was recorded was done ("success"), was not ("failure"), or has not been judged."""
        if self.recorder:
            self._recordings.append(self.recorder.finish(self.controller.events[self._record_event_start:],outcome))
            self.recorder=None
            self.record_button.setText(tr("开始录制"))
            self.record_label.setText(tr("正在后台保存并校验录制数据…"))
        self._finish_recordings(wait=wait)

    def _finish_recordings(self, *, wait=False):
        while self._recordings and (wait or self._recordings[0].done()):
            future = self._recordings.pop(0)
            try:
                path,validation,skipped=future.result()
                self.last_record_path=path
                if validation["success"]:
                    self.log(f"录制校验通过：{validation['samples']} 组双视角与状态")
                else:self.log("录制数据未满足导出条件："+"；".join(validation["errors"]))
                if skipped:self.log(f"录制写入繁忙，已跳过 {skipped} 组同步样本")
                if self.recorder is None:self.record_label.setText(tr("已保存：{path}",path=path.name))
            except Exception as exc:
                self.log(f"录制保存失败：{exc}")
                if self.recorder is None:self.record_label.setText(tr("录制保存失败，请查看事件日志"))

    def refresh(self):
        if self._building:return
        c=self.controller;available=not self._busy and not self.occupied and c.phase in ("IDLE","JOGGING","HELD")
        self.plan_button.setEnabled(available and c.phase!="HELD" and self.object_mode.currentIndex()==0)
        self.execute_button.setEnabled(available and c.phase=="IDLE" and self._plan is not None)
        self.start_button.setEnabled(not self._busy and (not self.runner.active or (self.runner.waiting and not self.runner.paused)))
        # Nothing to stop once nothing is moving or being planned; Esc still works.
        self.stop_button.setEnabled(self._busy or self.occupied or self.runner.active or c.phase in ("MOVING","TRANSFER","JOGGING"))
        self.restore_button.setEnabled(available and c.phase!="HELD" and c.environment["floating_base"] and sum(c.attached.values())==1)
        custom=self.posture_mode.currentData() is None
        self.posture_save_button.setEnabled(available);self.posture_default_button.setEnabled(self.local is not None and not custom and self.posture_mode.currentData()!=self.local.default_posture)
        self.archive_button.setEnabled(self.local is not None);self.archive_clear_button.setEnabled(self.local is not None and self.local.archive is not None)
        note_text=tr("当前运行不读写本机设置。") if self.local is None else tr("保存内容：机器人型号、所选场景、循环与跟随、快放倍率、航天器质量、关节速度、操控选项、当前页面及面板折叠状态。写入本机 local/settings.json，下次启动时恢复。{state}",state=tr("已有保存的设置。") if self.local.archive is not None else tr("尚未保存。"))
        if self.archive_note.text()!=note_text:self.archive_note.setText(note_text)
        self.pause_button.setEnabled(self.pausable);self.step_button.setEnabled(self.runner.active or not self._busy)
        for button in (self.record_done,self.record_failed):button.setEnabled(self.recorder is not None)
        pause_text=tr("继续 / ⇧空格") if self.reviewing else tr("继续 / 空格") if self.paused else tr("暂停 / 空格")
        if self.pause_button.text()!=pause_text:self.pause_button.setText(pause_text)
        self.loop_box.setEnabled(self.runner.route_override is None)
        for w in (self.task_text,self.task_button,self.task_file_button,self.offer_button,self.offer_list,self.fault_button,*self.template_buttons):w.setEnabled(available and c.phase!="HELD")
        for w in (self.policy_box,self.policy_button,self.policy_refresh,self.trial_seed,self.trial_button):w.setEnabled(available and c.phase!="HELD" and not self._policy_wait and self.episode is None)
        for end,box in self.tool_boxes.items():
            box.setEnabled(available and c.phase in ("IDLE","HELD"))
            if not box.view().isVisible():box.setCurrentIndex(box.findData(c.tools[end]))
        self.fill_offers();self.show_steps()
        self.resume_button.setEnabled(c.phase=="HELD" and not self._busy)
        self.reset_button.setEnabled(not self._busy)
        for w in self.inputs+[self.object_mode,self.gizmo_mode,self.current_button,self.to_anchor_button,self.anchor_list,self.add_anchor_button,self.delete_anchor_button,self.route_list,self.route_add_button,self.route_remove_button,self.save_button,self.import_button,self.scene_combo]:w.setEnabled(available)
        for w in (self.go_anchor_button,self.go_anchor_editor_button):w.setEnabled(available and c.phase!="HELD" and not c.prop_held)
        has_prop=c.scene.prop is not None
        if self.prop_button.isHidden()==has_prop:self.prop_button.setVisible(has_prop)
        self.prop_button.setEnabled(available and c.phase=="IDLE")
        prop_text=tr("放下展示牌") if c.prop_held else tr("取展示牌")
        if self.prop_button.text()!=prop_text:self.prop_button.setText(prop_text)
        self.reference.setEnabled(available and self.object_mode.currentIndex()==0)
        surface_available=available and self.surface_combo.count()>0
        for widget in (self.surface_combo,self.surface_auto,self.surface_margin,self.surface_apply):widget.setEnabled(surface_available)
        for field in self.surface_fields:field.setEnabled(surface_available and not self.surface_auto.isChecked())
        try:
            status=c.docking_status(self.canvas.selected_anchor)
            self.transfer_button.setEnabled(available and status["ready"])
            name=c.scene.anchor(status["anchor_id"]).name
            state=tr("已到位，可锁紧并交接支撑") if status["ready"] else tr("活动端握持展示牌期间不可对接锚点") if status["holding_prop"] else tr("当前已占用") if status["occupied"] else tr("待对接：{position:.1f}mm / {angle:.1f}°",position=status['position_error_m']*1000,angle=np.rad2deg(status['orientation_error_rad']))
            self.dock_label.setText(tr("锚点：{name}\n{state}",name=name,state=state))
        except ValueError:self.transfer_button.setEnabled(False)
        p,r=pose_error(c.physics.tcp(c.free_end),c.target)
        support_name=c.scene.anchor(c.anchor_ids[c.support]).name
        self.host_mass_field.setEnabled(bool(c.environment["floating_base"]))

        self.metrics.setText(tr("支撑 {support} · {support_name}    活动端 {free_end}\n目标误差 {position:.2f}mm / {angle:.2f}°\n{environment}",support=c.support,support_name=support_name,free_end=c.free_end,position=p*1000,angle=np.rad2deg(r),environment=tr(self.environment_text())))
        hint=tr("回溯中 · 空格回放或暂停回放，←/→ 快退快进，Shift+空格继续运动") if self.reviewing else tr("演示已暂停 · 空格继续，Shift+Enter 步进") if self.runner.paused else tr("单步已完成 · Enter 继续路线，Shift+Enter 下一步") if self.runner.waiting else tr("已暂停 · 空格继续") if self._held else ""
        status_text=(hint+"\n" if hint else "")+tr(c.message)
        if self.status.text()!=status_text:self.status.setText(status_text)
        now_eye=time.perf_counter()
        if c.free_end!=self._last_eye_end or now_eye-self._last_eye_status>=.2 or c.free_end not in self.view.eye_status:
            self._last_eye_end=c.free_end;self._last_eye_status=now_eye
            camera_status=self.view.eye_status[c.free_end]=self.view.first_person_status(c.free_end)
        else:
            camera_status=self.view.eye_status[c.free_end]
        overlap=camera_status and camera_status.get("geometry_overlap")
        eye_text=tr("活动端 {free_end} · 中心孔第一视角 / 原始画面 · 光路需校准",free_end=c.free_end) if overlap else tr("活动端 {free_end} · 中心孔第一视角 / 原始画面",free_end=c.free_end)
        if self.eye_title.text()!=eye_text:self.eye_title.setText(eye_text)
        mark=self.alignment_mark()
        if mark!=self.eye.alignment:
            self.eye.alignment=mark
            if not self.eye._gpu_active:self.eye.update()
        route_info=self.runner.status()
        # Who has the robot just now: a person, a policy, or a task or route carried out for the operator.
        policy=self.runner.active and self.policy_skill is not None and self.runner.skill is self.policy_skill
        holder=tr("人工接管") if c.takeover else tr("策略") if policy else tr("自动") if (self.runner.active and not self.runner.waiting) or self._busy else tr("人工")
        self.footer.setText(tr("{phase}   |   操控方 {holder}   |   {route}   |   仿真 {time:.2f}s   |   实际 {rate:.1f}×   |   {fps:.0f} FPS   |   锚点 {anchors} 个",phase='PAUSED' if self.paused else c.phase,holder=holder,route=tr(route_info),time=c.physics.data.time,rate=self._rate,fps=self._fps,anchors=len(c.scene.anchors)))
        self.hud.update_state()

    def tick(self):
        try:
            now=time.perf_counter();self._last_tick=now;elapsed=min(now-self._last_wall,.12);self._last_wall=now
            log_rev=self.logs.document().revision()
            self.keyboard_tick(elapsed);self.gamepad_tick(now,elapsed);self.live_tick(now);self.policy_tick();self.calibration_tick();self.state_tick(now)
            self.review_tick(elapsed)
            if not self.paused:
                self.leave_review()
                speed=self.speed.value() if self.runner.active and not self.runner.waiting else 1
                self._accumulator+=elapsed*speed
                timestep=self.controller.config["timestep_s"]
                # Simulate what the playback rate asks for, in short runs so the
                # route keeps up, for as long as the frame allows. What does not
                # fit is not owed later: the rate shown is the rate achieved.
                deadline=time.perf_counter()+(self.FAST_STEP_BUDGET_S if speed>self.FAST_PLAYBACK else self.STEP_BUDGET_S)
                while self._accumulator>=timestep:
                    steps=min(int(self._accumulator/timestep),25)
                    self.controller.step(steps);self._accumulator-=steps*timestep
                    self.record_history();self.force_tick();self.runner.update();self.advance_route()
                    if time.perf_counter()>=deadline:
                        self._accumulator=0;break
                self.runner.update();self.advance_route()
            self.view.update_camera(elapsed,include_payload=bool(self.controller.prop_held))
            c=self.controller
            if self.recorder is not None and c.physics.data.time-self._last_record>=.1:
                try:
                    eye,depth=self.view.render_first_person_rgbd(c.free_end)
                    camera=self.view.first_person_calibration(c.free_end,status=self.view.eye_status[c.free_end])
                    self.recorder.capture(c.snapshot(),self.view.render(),self.view.calibration(),eye,camera,depth)
                    self._last_record=float(c.physics.data.time)
                except Exception as exc:
                    self.log(f"录制已停止：{exc}")
                    self.end_record()
            self._finish_recordings()
            events=c.events[self._last_events:];self._last_events=len(c.events)
            for event in events:
                self.note_recovery(event)
                if event["kind"]=="skill_retry":self.log(f"{event['skill']} 未完成（{event['reason']}），第 {event['attempt']} 次重试")
                if event["kind"]=="skill_skipped":self.log(f"{event['skill']} 未完成（{event['reason']}），按任务设定跳过")
                if event["kind"] in ("execution_completed","support_transferred","hold","task_failed","route_cycle_completed","prop_grasped","prop_raised","prop_placed"):
                    self.log(c.message)
                    if event["kind"]=="execution_completed":
                        turned=np.rad2deg(event["rotation_rad"]);most=int(np.argmax(turned))
                        planned="" if event["planned_sweep_m"] is None else N_("（计划 {rotation:.0f}° / {sweep:.2f} m）").format(rotation=np.rad2deg(sum(event['planned_rotation_rad'])),sweep=event['planned_sweep_m'])
                        self.log(f"本段转角 {turned.sum():.0f}° · 扫掠 {event['sweep_m']:.2f} m{planned} · 最大 J{most+1} {turned[most]:.0f}°")
                        self.log(f"本段角动量峰值 {event['peak_angular_momentum_nms']:.3f} N·m·s、累计交换 {event['angular_momentum_exchange_nms']:.2f} N·m·s · 线动量峰值 {event['peak_linear_momentum_kgms']:.3f} kg·m/s、累计交换 {event['linear_momentum_exchange_kgms']:.2f} kg·m/s")
                        if event.get("host_turn_rad") is not None:
                            expected="" if event["planned_host_turn_rad"] is None else N_("（预计 {turn:.2f}°）").format(turn=np.rad2deg(np.linalg.norm(event['planned_host_turn_rad'])))
                            self.log(f"本段基座偏转 {np.rad2deg(np.linalg.norm(event['host_turn_rad'])):.2f}°{expected} · 相对初始 {np.rad2deg(np.linalg.norm(self.controller.host_turn_wanted())):.2f}°")
                    if event["kind"]=="support_transferred":self.sync_lists()
            if now-self._last_hud_wall>=.08:
                self._last_hud_wall=now
                self.refresh()
                if self.recorder:
                    rec_text=tr("录制中：{count} 组同步样本 · 跳过 {skipped} 组",count=self.recorder.count,skipped=self.recorder.skipped)
                    if self.record_label.text()!=rec_text:self.record_label.setText(rec_text)
            if self.logs.document().revision()!=log_rev:
                # Flush discrete log repaints separately so they do not merge with
                # SceneCanvas's full-viewport update and dirty all 117 HUD widgets.
                QCoreApplication.sendPostedEvents(self,QEvent.Type.UpdateRequest)
            # The overview, the end camera and the HUD are composed together,
            # so each frame costs one window flush.
            self.canvas.update()
            if now-self._fps_at>=1:
                painted=self.canvas.painted_frames
                self._fps=(painted-self._painted_at_fps_update)/(now-self._fps_at)
                self._painted_at_fps_update=painted
                simulated=float(self.controller.physics.data.time)
                self._rate=max(0.,simulated-self._rate_from)/(now-self._fps_at);self._rate_from=simulated
                self._fps_at=now
        except Exception as exc:
            self.timer.stop();self.controller.submit(Stop("panel","界面运行异常"));self.error(exc)  # i18n: keep
            folder=ROOT/"outputs"/"logs";folder.mkdir(parents=True,exist_ok=True);(folder/"last_error_v02.txt").write_text(traceback.format_exc(),encoding="utf-8")

    def _screen_refresh_hz(self):
        screen=self.screen() or QApplication.primaryScreen()
        rate=float(screen.refreshRate()) if screen is not None else 0.
        return rate if rate>=30. else 60.

    def _frame_interval_ms(self):
        """Nominal frame period matching the active display refresh rate (16 ms at 60 Hz, 8 ms at 120 Hz)."""
        return max(4,min(16,int(1000/self._screen_refresh_hz())))

    def _watchdog_interval_ms(self):
        """Fallback timer period safely above one VSync frame so frameSwapped drives steady rendering."""
        return max(16,int(np.ceil(1350/self._screen_refresh_hz())))

    def _on_frame_swapped(self):
        if not self.timer.isActive() or self._swap_pending:return
        self._swap_pending=True
        rate=self._screen_refresh_hz()
        elapsed=time.perf_counter()-self._last_tick
        if elapsed>=.82/rate:
            QTimer.singleShot(0,self,self._tick_on_swap)
        else:
            # Guard against driver-forced VSync OFF spinning above display refresh rate.
            QTimer.singleShot(max(1,round((1./rate-elapsed)*1000)),self,self._tick_on_swap)

    def _tick_on_swap(self):
        self._swap_pending=False
        if not self.timer.isActive():return
        self.timer.start(self._watchdog_interval_ms())
        self.tick()

    def _rearm_timer(self):
        # Transient startup timers created during widget construction can exhaust
        # Windows' 16-slot WinMM multimedia timer limit (timeSetEvent), silently
        # downgrading the __init__ timer to coarse 15.625 ms SetTimer ticks
        # (~31.25 ms / 32-40 FPS). Re-arming once the event loop starts acquires
        # a true high-resolution timer and syncs the interval to the active screen.
        if not self.timer.isActive():return
        self.timer.stop()
        self.timer.setInterval(self._watchdog_interval_ms())
        self.timer.start()

    def showEvent(self,event):
        super().showEvent(event)
        handle=self.windowHandle()
        if handle is not None and not self._screen_hooked:
            self._screen_hooked=True
            handle.screenChanged.connect(lambda _screen:self._rearm_timer())

    def closeEvent(self,event):
        self.leave_review()
        self.timer.stop();self._keys.clear();self.runner.stop();self.cancel_worker()
        self._planner.close();self.policy_host.stop();self.job.stop()
        self.end_record(wait=True);QApplication.instance().removeEventFilter(self);self.view.close();event.accept()


def run(smoke=False):
    from .qt_runtime import prepare_qt_plugins,ui_font
    prepare_qt_plugins()
    app=QApplication.instance() or QApplication([]);app.setFont(QFont(ui_font(),10))
    # The smoke run checks the defaults, so it leaves this machine's settings alone.
    window=Workbench(None if smoke else LocalState())
    if smoke:window.show()
    else:window.showMaximized()
    result={"success":False}
    if smoke:
        from PySide6.QtTest import QTest
        from PySide6.QtCore import QObject,Slot
        class ProgressObserver(QObject):
            @Slot(object,int)
            def inspect(self,stats,token):
                # Inspect the real GUI update before the result signal clears
                # _busy. A fast plan can finish between 80 ms polling ticks.
                if token==window._token and window._busy and stats.get('residual_evaluations',0)>0:
                    expected=window.planning_counts(stats)
                    if expected in window.plan_info.text() and expected in window.planning_metrics.text():
                        result['planning_counts_live']=True
        # The check sets the playback rate it was written for, whatever the default is.
        window.speed.setValue(6)
        state={"stage":0,"since":time.perf_counter()};started=time.perf_counter()
        def finish(success,error=None):
            result["success"]=bool(success)
            if error:result["error"]=str(error)
            window.end_record(wait=True)
            if window.last_record_path:
                result["episode"]=str(window.last_record_path);result["recording_validation"]=validate_episode(window.last_record_path)
            result.update(support=window.controller.support,phase=window.controller.phase,timer_active=window.timer.isActive(),scene=window.controller.scene.id)
            window.grab().save(str(ROOT/"outputs"/"ui_acceptance.png"))
            (ROOT/"outputs"/"gui_smoke.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
            timer.stop();window.close();app.quit()
        def check():
            try:
                now=time.perf_counter()
                if now-started>50 or not window.timer.isActive():raise RuntimeError(window.controller.message)
                if state["stage"]==0 and window.canvas.painted_frames:
                    window.canvas.setFocus();state["camera"]=window.view.camera.lookat.copy();state["target"]=window.controller.target.copy()
                    QTest.keyPress(window.canvas,Qt.Key.Key_W);state.update(stage=1,since=now)
                elif state["stage"]==1 and now-state["since"]>.22:
                    QTest.keyRelease(window.canvas,Qt.Key.Key_W)
                    result["observer_translation"]=bool(np.linalg.norm(window.view.camera.lookat-state["camera"])>.01 and np.array_equal(window.controller.target,state["target"]))
                    if not result["observer_translation"]:raise RuntimeError("无修饰键未移动观察视角或误动末端")  # i18n: keep
                    state["position"]=window.controller.target[:3,3].copy()
                    QTest.keyPress(window.canvas,Qt.Key.Key_Q,Qt.KeyboardModifier.ShiftModifier);state.update(stage=10,since=now)
                elif state["stage"]==10 and now-state["since"]>.22:
                    QTest.keyRelease(window.canvas,Qt.Key.Key_Q,Qt.KeyboardModifier.ShiftModifier)
                    result["keyboard_translation"]=bool(window.controller.target[2,3]>state["position"][2]+.001)
                    if not result["keyboard_translation"]:raise RuntimeError("键盘目标调整未生效")  # i18n: keep
                    state["rotation"]=window.controller.target[:3,:3].copy()
                    QTest.keyPress(window.canvas,Qt.Key.Key_D,Qt.KeyboardModifier.ControlModifier);state.update(stage=11,since=now)
                elif state["stage"]==11 and now-state["since"]>.18:
                    QTest.keyRelease(window.canvas,Qt.Key.Key_D,Qt.KeyboardModifier.ControlModifier)
                    result["keyboard_rotation"]=bool(Rotation.from_matrix(window.controller.target[:3,:3] @ state["rotation"].T).magnitude()>np.deg2rad(.5))
                    if not result["keyboard_rotation"]:raise RuntimeError("键盘旋转未生效")  # i18n: keep
                    from .ui_keyboard_checks import verify
                    result.update(verify(window))
                    from .ui_view_checks import verify as verify_view
                    result.update(verify_view(window))
                    window.reset_scene();window.canvas.repaint()
                    axis=next(iter(window.canvas.handles));tip,_=window.canvas.handles[axis];point=QPoint(int(tip[0]),int(tip[1]));old=window.controller.target.copy()
                    QTest.mousePress(window.canvas,Qt.MouseButton.LeftButton,pos=point);QTest.mouseMove(window.canvas,point+QPoint(24,0),delay=20);QTest.mouseRelease(window.canvas,Qt.MouseButton.LeftButton,pos=point+QPoint(24,0))
                    result["gizmo_translation"]=bool(np.linalg.norm(window.controller.target[:3,3]-old[:3,3])>.001)
                    if not result["gizmo_translation"]:raise RuntimeError("鼠标拖拽坐标轴未生效")  # i18n: keep
                    window.gizmo_mode.setCurrentIndex(1);window.canvas.repaint()
                    tip,_=window.canvas.handles[next(iter(window.canvas.handles))];point=QPoint(int(tip[0]),int(tip[1]));old=window.controller.target.copy()
                    QTest.mousePress(window.canvas,Qt.MouseButton.LeftButton,pos=point);QTest.mouseMove(window.canvas,point+QPoint(20,-8),delay=20);QTest.mouseRelease(window.canvas,Qt.MouseButton.LeftButton,pos=point+QPoint(20,-8))
                    result["gizmo_rotation"]=bool(Rotation.from_matrix(window.controller.target[:3,:3] @ old[:3,:3].T).magnitude()>np.deg2rad(.5))
                    window.gizmo_mode.setCurrentIndex(0)
                    window.reset_scene();window.select_anchor("g2");window.object_mode.setCurrentIndex(1)
                    old=window.controller.scene.anchor("g2").pose.copy();window.inputs[0].setValue(window.inputs[0].value()+20)
                    result["anchor_edit"]=bool(abs(window.controller.scene.anchor("g2").pose[0,3]-old[0,3]-.02)<1e-6)
                    window.inputs[3].setValue(window.inputs[3].value()+10)
                    result["anchor_rotation"]=bool(Rotation.from_matrix(window.controller.scene.anchor("g2").pose[:3,:3] @ old[:3,:3].T).magnitude()>np.deg2rad(9))
                    window.save_scene_to(ROOT/"outputs"/"gui_custom_scene.json")
                    result["scene_save_reload"]=len(load_scene(ROOT/"outputs"/"gui_custom_scene.json").anchors)==5
                    window.reset_scene();window.object_mode.setCurrentIndex(0);window.select_anchor("g1")
                    window.follow_box.setChecked(True)
                    result['follow_moving_frames']=0;result['follow_moving_all_inside']=True
                    QTest.mouseClick(window.go_anchor_button,Qt.MouseButton.LeftButton)
                    state['progress_observer']=ProgressObserver(window)
                    window._planner.progress.connect(state['progress_observer'].inspect)
                    window.start_record(ROOT/"outputs"/"gui_smoke_episode");state.update(stage=2,since=now)
                elif state['stage']==2:
                    if window._busy and window._last_planning_stats.get('residual_evaluations',0)>0 and '残差计算' in window.plan_info.text():result['planning_counts_live']=True  # i18n: keep
                    if window.controller.phase=='MOVING':
                        pts=[window.view.project(p) for p in window.view.robot_bounds_points()]
                        inside=all(p is not None and 0<p[0]<window.view.width and 0<p[1]<window.view.height for p in pts)
                        result['follow_moving_frames']+=1;result['follow_moving_all_inside']&=inside
                    if window.controller.support=='B':
                        stats=window._last_planning_stats
                        result['planning_counts_complete']=stats.get('ik_calls',0)>0 and stats.get('residual_evaluations',0)>0 and stats.get('collision_checks',0)>0
                        result['gui_planning_statistics']=stats.copy()
                        window.stop_all();state.update(stage=3,since=now)
                elif state["stage"]==3 and now-state["since"]>.35:
                    result["first_person_switch"]=window.controller.free_end=="A";docked_eye=window.view.render_first_person("A")
                    result["docked_first_person_preserved"]=window.view.eye_status["A"]["frame_valid"] and not window.view.eye_status["A"]["image_replaced"] and float(np.std(docked_eye))>10
                    result["registered_anchor_handoff"]=window.controller.anchor_ids["B"]=="g1"
                    result["selected_anchor_navigation"]=window.runner.route_override==["g1"] and window.controller.anchor_ids["B"]=="g1"
                    result["stop_preserves_support"]=window.controller.phase=="HELD" and window.controller.attached["B"]
                    finish(all(result.get(k) for k in ("observer_translation","observer_six_directions","observer_preserves_orbit","observer_during_task","keyboard_alt_fine_all_modes","keyboard_live_modifier_switch","keyboard_robot_mode_does_not_edit_anchor","keyboard_disable_clears_hold","keyboard_text_focus_protected","keyboard_label","keyboard_translation","keyboard_rotation","gizmo_translation","gizmo_rotation","anchor_edit","anchor_rotation","scene_save_reload","first_person_switch","docked_first_person_preserved","registered_anchor_handoff","selected_anchor_navigation","stop_preserves_support",'viewport_adapts_and_picking_aligns','smooth_follow_frames_robot_without_moving_it','manual_pan_exits_follow','mouse_wheel_keeps_follow_and_remembers_distance','planning_counts_live','planning_counts_complete','follow_moving_all_inside')) and result['follow_moving_frames']>5)
            except Exception as exc:finish(False,exc)
        timer=QTimer();timer.setInterval(80);timer.timeout.connect(check);timer.start()
    exit_code=app.exec()
    return (0 if result["success"] else 1) if smoke else exit_code
