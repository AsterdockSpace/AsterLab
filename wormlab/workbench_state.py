"""What is going on inside, shown as it happens.

Which backend the controller is talking to, who is driving and with what,
what one instant of the robot is written down as, how often each kind of
data goes by and to whom, and the requests made of the controller with what
became of each. Nothing here changes anything: it is the place to look when
the robot does not do what was asked.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QLabel,QTreeWidget,QTreeWidgetItem

from .gamepad import describe,load_table
from .i18n import N_,tr
from .observation import ACTION_HZ,SCHEMA

BACKENDS={"simulation":N_("仿真（MuJoCo 动力学）"),"bench":N_("带误差实验台（仿真）"),"replay":N_("回放（按录制内容向控制器重放片段）"),"hardware":N_("真机")}
SOURCES={None:N_("无"),"keyboard":N_("键盘"),"mouse":N_("鼠标"),"panel":N_("面板"),"gamepad":N_("手柄"),"planner":N_("规划器"),"operator":N_("脚本操作员")}
INTENTS={"EndPose":N_("活动端位姿目标"),"EndTwist":N_("活动端速度指令"),"JointTarget":N_("关节角目标"),"JointDelta":N_("关节角增量"),"Trajectory":N_("执行规划路径"),"Transfer":N_("锁紧并交接支撑"),"Survey":N_("实测登记锚点"),
         "Grasp":N_("拾取展示牌"),"PutDown":N_("放回展示牌"),"ReleaseWing":N_("释放太阳翼"),"Grip":N_("夹持物体"),"Ungrip":N_("释放物体"),"TakeTool":N_("取作业部"),"StowTool":N_("放回作业部"),"Stop":N_("停止"),"Resume":N_("解除保持")}


def who(source):
    """Who asked, in the window's words."""
    if source is None or source in SOURCES:return tr(SOURCES[source])
    kind,_,name=str(source).partition(":")
    return tr("技能 {name}",name=name) if kind=="skill" else tr("策略 {name}",name=name) if kind=="policy" else kind+" "+name


class StateWatching:
    """The watching part of the window. It is mixed into the window and reads its controller; it asks nothing of it."""

    def build_state_page(self,layout):
        self.section(layout,tr("控制后端"));self.backend_note=self._state_label(layout)
        self.section(layout,tr("操控来源与输入设备"));self.device_note=self._state_label(layout)
        self.section(layout,tr("键位"));self.keys_note=self._state_label(layout);self._keys_table=load_table()
        self.section(layout,tr("当前观测（{schema}）",schema=SCHEMA));self.observation_note=self._state_label(layout)
        self.observation_note.setToolTip(tr("界面显示、片段录制与策略输入共用同一组观测字段，字段表见 docs/2.0接口规范.md。"))
        self.section(layout,tr("数据流"))
        self.stream_tree=QTreeWidget();self.stream_tree.setHeaderLabels([tr("数据"),tr("频率"),tr("使用方")]);self.stream_tree.setRootIsDecorated(False);self.stream_tree.setMaximumHeight(132)
        self.stream_tree.setColumnWidth(0,108);self.stream_tree.setColumnWidth(1,80);layout.addWidget(self.stream_tree)
        self.section(layout,tr("请求记录"))
        said=QLabel(tr("键盘、手柄、面板、技能与策略均以请求的形式向控制器提交操作。此处列出请求记录及其处理结果（接受，或拒绝及原因）。手动拖动每秒提交数十次请求，仅在结果变化时记录一条。"))
        said.setWordWrap(True);said.setObjectName("subtitle");layout.addWidget(said)
        self.intent_tree=QTreeWidget();self.intent_tree.setHeaderLabels([tr("时刻"),tr("来源"),tr("请求"),tr("结果")]);self.intent_tree.setRootIsDecorated(False);self.intent_tree.setMinimumHeight(190)
        self.intent_tree.setColumnWidth(0,52);self.intent_tree.setColumnWidth(1,70);self.intent_tree.setColumnWidth(2,118);layout.addWidget(self.intent_tree)
        layout.addStretch();self._state_shown=-1.;self._intents_shown=None

    def _state_label(self,layout):
        label=QLabel();label.setWordWrap(True);label.setObjectName("subtitle");label.setTextInteractionFlags(label.textInteractionFlags().TextSelectableByMouse);layout.addWidget(label);return label

    def state_tick(self,now):
        """Bring the page up to date, a few times a second and only while it is the page shown."""
        if self.tabs.currentIndex()!=self.STATE_PAGE or now-self._state_shown<.25:return
        self._state_shown=now;self.show_state()

    def show_state(self):
        c=self.controller;row=c.snapshot();degrees=lambda values:" ".join(f"{value:6.1f}" for value in np.rad2deg(values))
        self.backend_note.setText("\n".join((tr(BACKENDS.get(row['source'],row['source'])),
                                             tr("时间 {time:.2f} s　{fresh}　积分步长 {step:.0f} ms",time=row['sim_time_s'],fresh=tr("本帧与上一帧相同") if row['stale'] else tr("数据已更新"),step=c.config['timestep_s']*1000))
                                            +((tr("片段回看期间，机器人不接受指令。"),) if self.episode is not None else ())))
        # The pad is read where it is listened to; here only what was found of it is repeated.
        drive=self.pad_drive()
        device=tr("手柄：未启用（可在“操控”页勾选“启用手柄”）") if self.gamepad is None or not self.gamepad_box.isChecked() else tr("手柄：已连接（{drive}）",drive=drive) if drive else tr("手柄：已启用，未检测到手柄")
        self.device_note.setText("\n".join((tr("当前操控来源：{source}　人工已接管",source=who(c.intent_source)) if c.takeover else tr("当前操控来源：{source}",source=who(c.intent_source)),
                                            tr("键盘与鼠标：{keys}",keys=tr("可用") if self.keyboard_box.isChecked() else tr("按键控制未启用")),device,tr("对接辅助：{assist}",assist=tr("开") if c.assist_on else tr("关")))))
        self.keys_note.setText(tr("键盘：W/S、A/D、Q/E 分别沿前后、左右、上下移动视角；加按 Shift 移动活动端，加按 Ctrl 旋转活动端，加按 Alt 微调。Enter 运行路线，空格暂停，Esc 停止。\n手柄（键位可在 config/gamepad.json 中修改）：\n{table}",table=tr(describe(self._keys_table))))
        end=np.asarray(row["ee_pose_support"]);clamp=row["clamp"];force=row.get("tool_force_n")
        self.observation_note.setText("\n".join((
            tr("阶段 {phase}{stage}　支撑端 {support} 在 {anchor}　活动端 {free_end}　场景 {scene}",phase=row['phase'],stage=f" · {row['transfer_stage']}" if row["transfer_stage"] else "",
               support=row['support'],anchor=row['anchor_ids'][row['support']],free_end=row['free_end'],scene=row['scene_id']),
            tr("关节角 °　{angles}",angles=degrees(row["q_rad"])),tr("关节指令 °　{angles}",angles=degrees(row["command_q_rad"])),tr("关节力矩 N·m　{torques}",torques=" ".join(f"{value:6.2f}" for value in row["actuator_torque_nm"])),
            tr("活动端位置（支撑端坐标系）mm　{position}",position=" ".join(f"{value*1000:7.1f}" for value in end[:3,3])),
            tr("锁紧轴　{locks}",locks="　".join(tr("{name}（{end} 端）{state} {torque:.2f} N·m",name=lock['name'],end=at,state=lock['state'],torque=lock['torque_nm']) for at,lock in clamp.items())),
            tr("作业部受力 N　{forces}",forces="　".join(tr("{end} 端 {force}",end=at,force=tr("未安装作业部") if value is None else f"{np.linalg.norm(value):.2f}") for at,value in force.items())))))
        period=c.CONTROL_STEPS*c.config["timestep_s"];recording=self.recorder is not None
        streams=((tr("关节状态与指令"),f"{1/period:.0f} Hz",tr("控制器：运动监视、对接反馈、支撑交接")),(tr("观测"),f"{ACTION_HZ} Hz",tr("录制（录制中）、策略") if recording else tr("录制、策略")),
                 (tr("活动端相机画面"),f"{ACTION_HZ} Hz",tr("录制、策略；界面按帧率刷新")),(tr("动作"),f"{ACTION_HZ} Hz",tr("由策略输出，逐个转为请求")),(tr("事件"),tr("事件触发"),tr("事件面板、片段")))
        if self.stream_tree.topLevelItemCount()!=len(streams):
            self.stream_tree.clear();self.stream_tree.addTopLevelItems([QTreeWidgetItem(list(stream)) for stream in streams])
        else:self.stream_tree.topLevelItem(1).setText(2,streams[1][2])
        asked=[event for event in c.events if event["kind"]=="intent"][-14:];mark=(len(c.events),asked[-1]["sim_time_s"] if asked else None)
        if mark!=self._intents_shown:
            self._intents_shown=mark;self.intent_tree.clear()
            for event in reversed(asked):
                item=QTreeWidgetItem([f"{event['sim_time_s']:.1f} s",who(event["source"]),tr(INTENTS.get(event["intent"],event["intent"])),tr("接受") if event["accepted"] else tr("拒绝：{reason}",reason=tr(str(event["reason"])))])
                item.setToolTip(3,"" if event["accepted"] else tr(str(event["reason"])));self.intent_tree.addTopLevelItem(item)
