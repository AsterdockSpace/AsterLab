"""Choosing what is on the bench: which robot, and which scene.

The robots and the scenes are listed from where their files lie (see
``catalog``). This is the page of the window that shows them, says what each
is, and puts the one chosen in the window's hands.
"""
from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox,QDoubleSpinBox,QFileDialog,QHBoxLayout,QInputDialog,QLabel,QLineEdit,QSlider,QTreeWidget,QTreeWidgetItem

from . import catalog
from . import environment as places
from .config import ROOT,RobotConfig
from .i18n import N_,tr
from .intent import Refused
from .scenarios import SceneSpec,load_scene

#: Lights to try a scene under: what each is called, and the light as a scene file has it. The first leaves the scene its own.
class LibraryBrowsing:
    """The library part of the window. It is mixed into the window and uses its panels and its controller."""

    def build_library_controls(self,layout):
        self.section(layout,tr("机器人型号"))
        self.robot_box=QComboBox();layout.addWidget(self.robot_box)
        self.robot_box.setToolTip(tr("选择仿真所用的机器人型号；切换后以当前场景重新开始。\n新增型号：将配置文件置于 config/robots/，然后点击“重新读取型号和场景”。"))
        self.robot_note=QLabel();self.robot_note.setWordWrap(True);self.robot_note.setObjectName("subtitle");layout.addWidget(self.robot_note)
        self.section(layout,tr("场景库"))
        self.library_filter=QLineEdit();self.library_filter.setPlaceholderText(tr("按名称筛选"));self.library_filter.textChanged.connect(self.fill_library);layout.addWidget(self.library_filter)
        self.library_tree=QTreeWidget();self.library_tree.setHeaderHidden(True);self.library_tree.setIndentation(12);self.library_tree.setMinimumHeight(250)
        self.library_tree.currentItemChanged.connect(self.library_item_changed);self.library_tree.itemDoubleClicked.connect(lambda *_:self.open_library_scene());layout.addWidget(self.library_tree,1)
        self.library_note=QLabel(tr("选中场景查看说明；双击或点击下方按钮打开。"));self.library_note.setWordWrap(True);self.library_note.setObjectName("subtitle");layout.addWidget(self.library_note)
        self.library_open=self.button(tr("打开所选场景"),self.open_library_scene,"primary");layout.addWidget(self.library_open)
        self.library_reload=self.button(tr("重新读取型号和场景"),self.reload_library);layout.addWidget(self.library_reload)
        self.library_reload.setToolTip(tr("新增型号配置、保存或导入场景后，点击以刷新列表。"))
        self.section(layout,tr("导入航天器模型"))
        self.tool_controls(layout,"import",N_("导入航天器模型…"),self.choose_model,tr("将 STEP 文件或 GLB 模型转换为可部署机器人的航天器资产：显示采用模型外形，避障采用包络各部件的方盒，锚点按当前机器人型号跨多表面占位布置并校核通道。\nGLB 模型按文件尺寸导入，尺寸未与实物核对；需按实际尺寸缩放或指定环境时使用命令行工具。\n导入结果存于 assets/imported/，不纳入仓库；原模型不复制。大型模型的导入约需一至两分钟。"))
        self.fill_robots();self.robot_box.currentIndexChanged.connect(self.change_robot);self.fill_library()

    def fill_robots(self):
        """List the robots, keeping the one in use selected."""
        using=self.controller.config.path.resolve();self.robot_box.blockSignals(True);self.robot_box.clear()
        for entry in catalog.robots():self.robot_box.addItem(entry["name"],entry)
        index=next((i for i in range(self.robot_box.count()) if self.robot_box.itemData(i)["path"].resolve()==using),0)
        self.robot_box.setCurrentIndex(index);self.robot_box.blockSignals(False)
        self.robot_note.setText(tr(catalog.describe_robot(self.robot_box.currentData())))

    def fill_library(self,*_):
        """List the scenes group by group, those whose name has the words typed."""
        wanted=self.library_filter.text().strip().lower();self.library_tree.clear()
        for group in catalog.scenes():
            shown=[entry for entry in group["entries"] if wanted in entry["name"].lower()]
            if not shown:continue
            head=QTreeWidgetItem([tr("{title}　{count}",title=tr(group['title']),count=len(shown))]);head.setFlags(Qt.ItemFlag.ItemIsEnabled);self.library_tree.addTopLevelItem(head)
            for entry in shown:
                item=QTreeWidgetItem([entry["name"]]);item.setData(0,Qt.ItemDataRole.UserRole,entry);head.addChild(item)
            head.setExpanded(True)

    def reload_library(self):
        self.fill_robots();self.fill_library();self.log("已重新读取机器人型号和场景库")

    def library_item_changed(self,item,_previous=None):
        entry=item.data(0,Qt.ItemDataRole.UserRole) if item is not None else None
        self.library_note.setText(tr(entry["detail"]) if entry else tr("选中场景查看说明；双击或点击下方按钮打开。"))

    def open_library_scene(self):
        """Open the scene picked: through the menu at the top where it is listed there, added to it where it is not."""
        try:
            item=self.library_tree.currentItem();entry=item.data(0,Qt.ItemDataRole.UserRole) if item is not None else None
            if entry is None:raise Refused(N_("请先在场景库中选中一个场景"))
            if self._busy or self.occupied:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
            index=self.scene_combo.findData(str(entry["path"]))
            if index<0:
                self.scene_combo.blockSignals(True);self.scene_combo.addItem(entry["name"],str(entry["path"]));self.scene_combo.blockSignals(False);index=self.scene_combo.count()-1
            if index==self.scene_combo.currentIndex():self.change_scene(index)
            else:self.scene_combo.setCurrentIndex(index)
        except Exception as exc:self.error(exc)

    def change_robot(self,*_):
        """Put the robot picked on the bench, in the scene on show. Where it cannot stand there, the one in use stays."""
        entry=self.robot_box.currentData()
        if entry is None or entry["path"].resolve()==self.controller.config.path.resolve():return
        try:
            if self._busy or self.occupied:raise Refused(N_("当前任务执行中，请待其完成或先停止"))
            # Scenes kept from before stand the robot that was in use; they are read afresh for the new one.
            self.robot_path=entry["path"];self._scene_cache.clear();scene=load_scene(self.scene_combo.currentData(),config=RobotConfig(self.robot_path))
            try:self.replace_scene(scene)
            except Exception:
                self.robot_path=self.controller.config.path;raise
            self.robot_note.setText(tr(catalog.describe_robot(entry)));self.log("已换用机器人型号："+entry["name"]);self.refresh()
        except Exception as exc:
            self.error(exc);self.fill_robots()

    def choose_model(self):
        """Ask which model and what to call it, and bring it in."""
        path,_=QFileDialog.getOpenFileName(self,tr("选择航天器模型"),str(ROOT/"outputs"),tr("航天器模型 (*.stp *.step *.STP *.STEP *.glb *.GLB)"))
        if not path:return
        name,ok=QInputDialog.getText(self,tr("导入航天器模型"),tr("资产名称："),text=Path(path).stem)
        if ok and name.strip():self.import_model(path,name.strip())

    def import_model(self,path,name,identity=None):
        """Bring a spacecraft's model, a STEP file or a GLB, in as an asset, list it, and say where it is. ``identity`` names its folder; made from the file's name where not given."""
        path=Path(path)
        if not path.is_file():raise Refused(N_("文件不存在：{path}").format(path=path))
        identity=identity or re.sub(r"[^0-9a-z]+","_",path.stem.lower()).strip("_") or "imported"

        def done(ok,lines):
            if not ok:return None
            self.reload_library();found=self.library_tree.findItems(name,Qt.MatchFlag.MatchExactly|Qt.MatchFlag.MatchRecursive,0)
            if found:self.library_tree.setCurrentItem(found[0]);self.library_tree.scrollToItem(found[0])
            return tr("已导入“{name}”，列于场景库“航天器（由模型导入）”分组，双击打开。锚点与质量为占位数据，详见其说明。",name=name)
        self.run_tool("import","import_step.py",[path,"--id",identity,"--name",name,"--robot",self.controller.config.path],done)

    def build_environment_controls(self,layout):
        """Where the robot is and how the light falls there, on the environment page: the place, the mass of a host that floats, and the two angles the light comes from."""
        self.section(layout,tr("环境"))
        self.environment_box=QComboBox()
        for ident in places.listed():self.environment_box.addItem(places.load(ident)["name"],ident)
        self.environment_box.setToolTip(tr("选择机器人所在的环境。天空、地面、重力、航天器是否漂浮与默认光照随环境整套切换，场景不复位。\n场景打开时使用其默认环境；此处的切换在场景另存后随场景保存。"))
        self.environment_box.currentIndexChanged.connect(self.environment_chosen);layout.addWidget(self.environment_box)
        self.environment_note=QLabel();self.environment_note.setWordWrap(True);self.environment_note.setObjectName("subtitle");layout.addWidget(self.environment_note)
        row=QHBoxLayout();row.addWidget(QLabel(tr("航天器质量 / kg")));self.host_mass_field=QDoubleSpinBox();self.host_mass_field.setRange(1,1e6);self.host_mass_field.setDecimals(0);self.host_mass_field.setSingleStep(50)
        self.host_mass_field.setValue(self.controller.environment["host_mass_kg"]);self.host_mass_field.setToolTip(tr("航天器自由漂浮时的质量，仅在本体漂浮的环境中起作用。"));row.addWidget(self.host_mass_field,1);layout.addLayout(row)
        self.bind_button=self.button(tr("设为该场景的默认环境"),self.bind_environment);layout.addWidget(self.bind_button)
        self.bind_button.setToolTip(tr("将当前环境写入场景文件或资产清单，此后打开该场景即处于此环境。\n仅适用于本机保存的场景与由模型导入的航天器。"))
        self.section(layout,tr("光照来向"))
        self.sun_sliders={};self.sun_labels={}
        for key,title,tip in (("azimuth_deg",tr("方位角"),tr("光照来向的方位角：绕场景 +Z 轴，自 +X 向 +Y 计。")),("elevation_deg",tr("高度角"),tr("光照来向的高度角：自场景水平面向上计；地面与月面环境不低于地平。"))):
            row=QHBoxLayout();row.addWidget(QLabel(title));slider=QSlider(Qt.Orientation.Horizontal);slider.setToolTip(tr("{tip}\n拖动即时生效，同时作用于总览与活动端相机，场景不复位。",tip=tip))
            slider.setRange(0,359) if key=="azimuth_deg" else slider.setRange(-90,90)
            label=QLabel();label.setMinimumWidth(44);label.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)
            slider.valueChanged.connect(self.light_turned);row.addWidget(slider,1);row.addWidget(label);layout.addLayout(row)
            self.sun_sliders[key]=slider;self.sun_labels[key]=label
        self.light_reset_button=self.button(tr("恢复环境默认光照"),self.reset_light);layout.addWidget(self.light_reset_button)
        self.sync_environment_controls()

    def sync_environment_controls(self):
        """Show where the scene is and where its light comes from, as the controller has them."""
        told=self.controller.surroundings();place=places.load(told["environment"]);e=self.controller.environment
        building,self._building=self._building,True
        try:
            self.environment_box.setCurrentIndex(self.environment_box.findData(told["environment"]))
            low,high=(int(round(value)) for value in told["elevation_range_deg"]);self.sun_sliders["elevation_deg"].setRange(low,high)
            for key,slider in self.sun_sliders.items():
                slider.setValue(int(round(told[key])) % 360 if key=="azimuth_deg" else int(round(told[key])));self.sun_labels[key].setText(f"{slider.value()}°")
        finally:self._building=building
        gravity=tr("微重力") if e["microgravity"] else tr("重力 {gravity:.2f} m/s²",gravity=e['gravity_m_s2']);base=tr("航天器自由漂浮") if e["floating_base"] else tr("基座固定")
        self.environment_note.setText(tr("{about}。\n{gravity}，{base}。画面与光强为占位数据。",about=tr(place["about"]),gravity=gravity,base=base) if place["status"]=="placeholder" else tr("{about}。\n{gravity}，{base}。",about=tr(place["about"]),gravity=gravity,base=base))
        self.host_mass_field.setEnabled(bool(e["floating_base"]))

    def environment_chosen(self,*_):
        """Put the scene on show in the place picked, as it stands."""
        if self._building:return
        try:
            told=self.controller.set_surroundings(self.environment_box.currentData())
            self.log("环境："+self.environment_text()+f"；光照方位角 {told['azimuth_deg']:.0f}°，高度角 {told['elevation_deg']:.0f}°")
        except Exception as exc:self.error(exc)
        self.sync_environment_controls();self.canvas.update();self.refresh()

    def light_turned(self,*_):
        """Have the light come from where the two sliders say."""
        if self._building:return
        try:self.controller.set_surroundings(azimuth_deg=self.sun_sliders["azimuth_deg"].value(),elevation_deg=self.sun_sliders["elevation_deg"].value())
        except Exception as exc:self.error(exc)
        for key,slider in self.sun_sliders.items():self.sun_labels[key].setText(f"{slider.value()}°")
        self.canvas.update()

    def reset_light(self):
        """Go back to the light the place has of its own."""
        try:
            self.controller.set_surroundings(self.controller.surroundings()["environment"]);self.log("光照：已恢复环境默认光照")
        except Exception as exc:self.error(exc)
        self.sync_environment_controls();self.canvas.update()

    def bind_environment(self):
        """Write the place the scene is in now into its file, to open in from then on."""
        try:
            told=self.controller.surroundings();catalog.bind(self.scene_combo.currentData(),told["environment"])
            self._scene_cache.pop(self.controller.scene.id,None);self.log(f"已将“{told['name']}”设为该场景的默认环境")
        except Exception as exc:self.error(exc)

    def robot_config(self):
        """The configuration of the robot chosen."""
        return RobotConfig(self.robot_path)

    def standing(self,scene,config):
        """A scene as the robot chosen stands in it: as it is for the robot the scenes were made for, worked out afresh for another."""
        return catalog.stand_if_needed(scene,config)
