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
from .observation import ACTION_HZ,SCHEMA

BACKENDS={"simulation":"仿真（MuJoCo 动力学）","bench":"带误差实验台（仿真）","replay":"回放（按录制内容向控制器重放片段）","hardware":"真机"}
SOURCES={None:"无","keyboard":"键盘","mouse":"鼠标","panel":"面板","gamepad":"手柄","planner":"规划器","operator":"脚本操作员"}
INTENTS={"EndPose":"活动端位姿目标","EndTwist":"活动端速度指令","JointTarget":"关节角目标","JointDelta":"关节角增量","Trajectory":"执行规划路径","Transfer":"锁紧并交接支撑","Survey":"实测登记锚点",
         "Grasp":"拾取展示牌","PutDown":"放回展示牌","ReleaseWing":"释放太阳翼","Grip":"夹持物体","Ungrip":"释放物体","TakeTool":"取作业部","StowTool":"放回作业部","Stop":"停止","Resume":"解除保持"}


def who(source):
    """Who asked, in the window's words."""
    if source is None or source in SOURCES:return SOURCES[source]
    kind,_,name=str(source).partition(":")
    return {"skill":"技能 ","policy":"策略 "}.get(kind,kind+" ")+name


class StateWatching:
    """The watching part of the window. It is mixed into the window and reads its controller; it asks nothing of it."""

    def build_state_page(self,layout):
        self.section(layout,"控制后端");self.backend_note=self._state_label(layout)
        self.section(layout,"操控来源与输入设备");self.device_note=self._state_label(layout)
        self.section(layout,"键位");self.keys_note=self._state_label(layout)
        self.keys_note.setText("键盘：W/S、A/D、Q/E 分别沿前后、左右、上下移动视角；加按 Shift 移动活动端，加按 Ctrl 旋转活动端，加按 Alt 微调。Enter 运行路线，空格暂停，Esc 停止。\n手柄（键位可在 config/gamepad.json 中修改）：\n"+describe(load_table()))
        self.section(layout,f"当前观测（{SCHEMA}）");self.observation_note=self._state_label(layout)
        self.observation_note.setToolTip("界面显示、片段录制与策略输入共用同一组观测字段，字段表见 docs/2.0接口规范.md。")
        self.section(layout,"数据流")
        self.stream_tree=QTreeWidget();self.stream_tree.setHeaderLabels(["数据","频率","使用方"]);self.stream_tree.setRootIsDecorated(False);self.stream_tree.setMaximumHeight(132)
        self.stream_tree.setColumnWidth(0,108);self.stream_tree.setColumnWidth(1,80);layout.addWidget(self.stream_tree)
        self.section(layout,"请求记录")
        said=QLabel("键盘、手柄、面板、技能与策略均以请求的形式向控制器提交操作。此处列出请求记录及其处理结果（接受，或拒绝及原因）。手动拖动每秒提交数十次请求，仅在结果变化时记录一条。")
        said.setWordWrap(True);said.setObjectName("subtitle");layout.addWidget(said)
        self.intent_tree=QTreeWidget();self.intent_tree.setHeaderLabels(["时刻","来源","请求","结果"]);self.intent_tree.setRootIsDecorated(False);self.intent_tree.setMinimumHeight(190)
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
        self.backend_note.setText(f"{BACKENDS.get(row['source'],row['source'])}\n时间 {row['sim_time_s']:.2f} s　{'本帧与上一帧相同' if row['stale'] else '数据已更新'}　积分步长 {c.config['timestep_s']*1000:.0f} ms"
                                  +("\n片段回看期间，机器人不接受指令。" if self.episode is not None else ""))
        # The pad is read where it is listened to; here only what was found of it is repeated.
        device="手柄：未启用（可在“操控”页勾选“启用手柄”）" if self.gamepad is None or not self.gamepad_box.isChecked() else "手柄："+("已启用，未检测到手柄" if "未连接" in self.gamepad_box.text() else "已连接"+self.gamepad_box.text().removeprefix("启用手柄"))
        self.device_note.setText(f"当前操控来源：{who(c.intent_source)}"+("　人工已接管" if c.takeover else "")+f"\n键盘与鼠标：{'可用' if self.keyboard_box.isChecked() else '按键控制未启用'}\n{device}\n对接辅助：{'开' if c.assist_on else '关'}")
        end=np.asarray(row["ee_pose_support"]);clamp=row["clamp"];force=row.get("tool_force_n")
        self.observation_note.setText("\n".join((
            f"阶段 {row['phase']}"+(f" · {row['transfer_stage']}" if row["transfer_stage"] else "")+f"　支撑端 {row['support']} 在 {row['anchor_ids'][row['support']]}　活动端 {row['free_end']}　场景 {row['scene_id']}",
            "关节角 °　"+degrees(row["q_rad"]),"关节指令 °　"+degrees(row["command_q_rad"]),"关节力矩 N·m　"+" ".join(f"{value:6.2f}" for value in row["actuator_torque_nm"]),
            "活动端位置（支撑端坐标系）mm　"+" ".join(f"{value*1000:7.1f}" for value in end[:3,3]),
            "锁紧轴　"+"　".join(f"{lock['name']}（{at} 端）{lock['state']} {lock['torque_nm']:.2f} N·m" for at,lock in clamp.items()),
            "作业部受力 N　"+"　".join(f"{at} 端 "+("未安装作业部" if value is None else f"{np.linalg.norm(value):.2f}") for at,value in force.items()))))
        period=c.CONTROL_STEPS*c.config["timestep_s"];recording=self.recorder is not None
        streams=((f"关节状态与指令",f"{1/period:.0f} Hz","控制器：运动监视、对接反馈、支撑交接"),("观测",f"{ACTION_HZ} Hz","录制"+("（录制中）" if recording else "")+"、策略"),
                 ("活动端相机画面",f"{ACTION_HZ} Hz","录制、策略；界面按帧率刷新"),("动作",f"{ACTION_HZ} Hz","由策略输出，逐个转为请求"),("事件","事件触发","事件面板、片段"))
        if self.stream_tree.topLevelItemCount()!=len(streams):
            self.stream_tree.clear();self.stream_tree.addTopLevelItems([QTreeWidgetItem(list(stream)) for stream in streams])
        else:self.stream_tree.topLevelItem(1).setText(2,streams[1][2])
        asked=[event for event in c.events if event["kind"]=="intent"][-14:];mark=(len(c.events),asked[-1]["sim_time_s"] if asked else None)
        if mark!=self._intents_shown:
            self._intents_shown=mark;self.intent_tree.clear()
            for event in reversed(asked):
                item=QTreeWidgetItem([f"{event['sim_time_s']:.1f} s",who(event["source"]),INTENTS.get(event["intent"],event["intent"]),"接受" if event["accepted"] else "拒绝："+str(event["reason"])])
                item.setToolTip(3,"" if event["accepted"] else str(event["reason"]));self.intent_tree.addTopLevelItem(item)
