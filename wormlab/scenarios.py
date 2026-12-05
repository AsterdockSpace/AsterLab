"""Editable declarative scenes. Anchors exist independently of a motion target."""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from .config import ROOT, RobotConfig
from .kinematics import Kinematics, transform, validate_pose
from .surfaces import validate_surface_settings

MAX_ANCHORS = 32
FLIP_B = transform(Rotation.from_euler("x", 180, degrees=True).as_matrix())


@dataclass
class Anchor:
    id: str
    name: str
    pose: np.ndarray
    surface: str = "floor"
    #: False while the pose is only what a drawing says: nobody has measured where the anchor really stands.
    surveyed: bool = True

    def mate(self, end):
        if end not in ("A", "B"):
            raise ValueError("未知末端")
        return self.pose.copy() if end == "A" else self.pose @ FLIP_B

    def to_dict(self):
        return {"id": self.id, "name": self.name, "pose": self.pose.tolist(), "surface": self.surface, **({} if self.surveyed else {"surveyed": False})}


def check_lighting(lighting):
    """The light of a scene, checked: brightness of the headlight and of the ambient light from 0 to 1, and the way the lamp shines.

    The lamp hangs over the scene and shines down in a cone, which lights nothing if it is turned level. With ``parallel``
    it is a sun instead: its rays all go the way ``direction`` says, so the light can come in low from the side.
    ``lamp`` is how bright it is, from 0 to 1; left out, it is as bright as it always was.
    """
    if not isinstance(lighting,dict) or set(lighting)-{"headlight","ambient","direction","parallel","lamp"}:raise ValueError("场景灯光只能包含 headlight、ambient、lamp、direction 和 parallel")
    checked={}
    if "parallel" in lighting:
        if not isinstance(lighting["parallel"],bool):raise ValueError("场景灯光的 parallel 须为 true 或 false")
        checked["parallel"]=lighting["parallel"]
    for key in ("headlight","ambient","lamp"):
        if key in lighting:
            value=lighting[key]
            if not isinstance(value,(int,float)) or isinstance(value,bool) or not 0<=value<=1:raise ValueError(f"场景灯光的 {key} 须在 0 到 1 之间")
            checked[key]=float(value)
    if "direction" in lighting:
        direction=np.asarray(lighting["direction"],dtype=float)
        if direction.shape!=(3,) or not np.isfinite(direction).all() or np.linalg.norm(direction)<1e-6:raise ValueError("场景灯光的 direction 须为非零的三维方向")
        checked["direction"]=direction.tolist()
    return checked


@dataclass
class SceneSpec:
    id: str
    name: str
    description: str
    anchors: list[Anchor]
    initial_q_deg: list[float]
    route: list[str]
    start_anchor: str
    obstacles: list[dict] = field(default_factory=list)
    loop: bool = True
    camera: dict = field(default_factory=dict)
    prop: dict | None = None
    legacy: bool = False
    surfaces: dict = field(default_factory=dict)
    #: The work part each end of the robot carries: {"A": name or None, "B": name or None}.
    tools: dict = field(default_factory=dict)
    #: Where work parts are kept: [{"id", "name", "pose", "tool": name or None}].
    holders: list = field(default_factory=list)
    #: Things the gripper can take hold of: [{"id", "name", "pose", "size_m", "mass_kg", "handle": {"pose", "width_m"}}].
    objects: list = field(default_factory=list)
    #: Sockets a plug goes into: [{"id", "name", "pose", "depth_m", "misplaced_m"}].
    sockets: list = field(default_factory=list)
    #: Solar wings that unfold on a hinge: [{"id", "name", "hinge", "length_m", "width_m", "deployed_deg", "stuck"}].
    wings: list = field(default_factory=list)
    #: What the robot stands on when it floats free: {"mass_kg", "inertia_kg_m2": [Ixx, Iyy, Izz], "com_m"}, with where the figures come from. None takes the configured box.
    host: dict | None = None
    #: Faults put into the scene: [{"kind": "anchor_failed" | "wing_stuck" | "module_fault" | "cell_damage", ...}].
    faults: list = field(default_factory=list)
    #: Places an object can be seated: [{"id", "name", "pose"}]. An object names the one it is in with "slot".
    slots: list = field(default_factory=list)
    #: The light the scene is seen in, where it differs from the usual: {"headlight", "ambient"} from 0 to 1, {"direction"} the way the lamp shines.
    lighting: dict = field(default_factory=dict)
    #: Space nobody has looked at, as boxes the robot may not enter: [[x, y, z, half x, half y, half z]] in the scene frame.
    #: They are not things: nothing is drawn for them and nothing in the simulation runs into them.
    unseen: list = field(default_factory=list)
    #: How many times the usual clearance is kept in this scene: more than once while the robot has not yet been run in it.
    clearance_factor: float = 1.
    #: Meshes drawn for the body the robot stands on, where it came from a CAD model: [{"file", "color"}], files named from the program's folder.
    #: They are only looked at. What the robot keeps clear of is the obstacles.
    meshes: list = field(default_factory=list)
    #: Named key module targets on the craft for close camera inspection and flaw detection: [{"id", "name", "point", "normal", "distance_m"}].
    inspections: list = field(default_factory=list)
    #: The place the scene is in, by the id of an environment (``wormlab.environment``): its sky, its ground, its gravity and how its light falls.
    #: Left empty, a scene is on the ground, or in orbit where it is a spacecraft.
    environment: str = ""

    def __post_init__(self):
        validate_surface_settings(self.surfaces)
        from .tooling import ENDS,check,check_holders
        check(self.tools);self.tools={end:self.tools.get(end) for end in ENDS};self.holders=check_holders(self.holders)
        from .objects import check_faults,check_inspections,check_objects,check_slots,check_sockets,check_wings
        self.slots=check_slots(self.slots);self.objects=check_objects(self.objects,self.slots);self.sockets=check_sockets(self.sockets);self.wings=check_wings(self.wings);self.faults=check_faults(self.faults);self.inspections=check_inspections(self.inspections)
        self.lighting=check_lighting(self.lighting)
        if not isinstance(self.environment,str) or not re.fullmatch(r"[A-Za-z0-9_-]{0,40}",self.environment):raise ValueError("场景所属环境须为环境的 ID")
        if self.environment and not self.lighting:
            # A scene that says where it is and nothing of its light is lit as that place is. One that says neither keeps the lamps a model has of its own.
            from . import environment as places
            self.lighting=check_lighting(places.light(places.load(self.environment)))
        boxes=np.asarray(self.unseen,dtype=float).reshape(-1,6) if len(self.unseen) else np.zeros((0,6))
        if not np.isfinite(boxes).all() or (boxes[:,3:]<=0).any():raise ValueError("未观测空间须为盒体的中心和三个正的半边长")
        self.unseen=boxes.tolist()
        if not isinstance(self.clearance_factor,(int,float)) or isinstance(self.clearance_factor,bool) or not 1<=self.clearance_factor<=4:raise ValueError("间隙倍数须在 1 到 4 之间")
        self.clearance_factor=float(self.clearance_factor)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", self.id):
            raise ValueError("场景 ID 只能包含字母、数字、下划线和短横线")
        if not 1 <= len(self.anchors) <= MAX_ANCHORS:
            raise ValueError(f"场景需要 1–{MAX_ANCHORS} 个锚点")
        ids = [a.id for a in self.anchors]
        if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", value) for value in ids):
            raise ValueError("锚点 ID 重复或格式无效")
        for a in self.anchors:
            a.pose = validate_pose(a.pose).copy()
        if self.start_anchor not in ids or any(value not in ids for value in self.route):
            raise ValueError("起点或路线引用了不存在的锚点")
        q = np.asarray(self.initial_q_deg, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("场景初始姿态须为七个有限角度")
        # A fault names what it is a fault of, and a wing that is to stick is made to.
        for fault in self.faults:
            if fault["kind"]=="anchor_failed" and fault["anchor"] not in ids:raise ValueError("故障引用了不存在的锚点："+fault["anchor"])
            if fault["kind"]=="module_fault" and fault["object"] not in [item["id"] for item in self.objects]:raise ValueError("故障引用了不存在的物体："+fault["object"])
            if fault["kind"]=="module_fault":next(item for item in self.objects if item["id"]==fault["object"])["faulty"]=True
            if fault["kind"]=="wing_stuck":
                wing=next((wing for wing in self.wings if wing["id"]==fault["wing"]),None)
                if wing is None:raise ValueError("故障引用了不存在的太阳翼："+fault["wing"])
                wing["stuck"]={"at_deg":fault["at_deg"],"torque_nm":fault["torque_nm"]}
        if self.host is not None:
            figures=[self.host.get("mass_kg"),*(self.host.get("inertia_kg_m2") or []),*(self.host.get("com_m") or [0,0,0])]
            if len(figures)!=7 or not all(isinstance(v,(int,float)) and np.isfinite(v) for v in figures) or min(figures[:4])<=0:raise ValueError("基座的质量和三个主惯量须为正数，质心为三个坐标")
        if len(self.obstacles) > 64:
            raise ValueError("场景障碍物超过 64 个")
        for obstacle in self.obstacles:
            if obstacle.get("type") not in ("box", "cylinder"):
                raise ValueError("障碍物类型须为 box 或 cylinder")
            p = np.asarray(obstacle.get("position"), dtype=float)
            size = np.asarray(obstacle.get("size"), dtype=float)
            required = 3 if obstacle["type"] == "box" else 2
            if p.shape != (3,) or size.shape != (required,) or not np.isfinite(p).all() or not np.isfinite(size).all() or (size <= 0).any():
                raise ValueError("障碍物尺寸或位置无效")
            angles=np.asarray(obstacle.get("rotation_deg",[0,0,0]),dtype=float)
            if angles.shape!=(3,) or not np.isfinite(angles).all():
                raise ValueError("障碍物旋转无效")
        if self.prop is not None:
            validate_pose(self.prop.get("grasp_pose"));validate_pose(self.prop.get("board_pose"))
            delta=np.asarray(self.prop.get("lift_delta_m"),dtype=float)
            if delta.shape!=(3,) or not np.isfinite(delta).all() or np.linalg.norm(delta)>2:
                raise ValueError("展示牌举升目标无效")
            if self.prop.get("model")!="kinematic_visual_prop":
                raise ValueError("当前只支持无载荷动力学的视觉展示牌")
            for pose in self.prop.get("presentation_board_poses",[]):validate_pose(pose)
            if "port_pose" in self.prop:validate_pose(self.prop["port_pose"])
            size=np.asarray(self.prop.get("size_m",[.4,.012,.104347826]),dtype=float)
            if size.shape!=(3,) or not np.isfinite(size).all() or (size<=0).any() or (size>1).any():
                raise ValueError("展示牌尺寸无效")
            if any(a not in ids for a in self.prop.get("return_route",[])):
                raise ValueError("展示牌返程引用了不存在的锚点")

    def anchor(self, anchor_id):
        for anchor in self.anchors:
            if anchor.id == anchor_id:
                return anchor
        raise ValueError("锚点不存在：" + str(anchor_id))

    def nearest(self, pose, end, exclude=()):
        choices = [(np.linalg.norm(a.mate(end)[:3, 3] - pose[:3, 3]), a) for a in self.anchors if a.id not in exclude]
        return min(choices, key=lambda item: item[0])[1] if choices else None

    def to_dict(self):
        return {"schema": "wormlab.scene/1", "id": self.id, "name": self.name, "description": self.description,
                "anchors": [a.to_dict() for a in self.anchors], "initial_q_deg": list(self.initial_q_deg),
                "route": list(self.route), "start_anchor": self.start_anchor, "obstacles": copy.deepcopy(self.obstacles),
                "loop": self.loop, "camera": copy.deepcopy(self.camera), "prop": copy.deepcopy(self.prop), "legacy": self.legacy,
                "surfaces":copy.deepcopy(self.surfaces),"tools":dict(self.tools),"holders":copy.deepcopy(self.holders),"objects":copy.deepcopy(self.objects),"slots":copy.deepcopy(self.slots),"sockets":copy.deepcopy(self.sockets),"wings":copy.deepcopy(self.wings),"host":copy.deepcopy(self.host),"faults":copy.deepcopy(self.faults),"lighting":copy.deepcopy(self.lighting),**({"environment":self.environment} if self.environment else {}),**({"unseen":copy.deepcopy(self.unseen)} if self.unseen else {}),**({"clearance_factor":self.clearance_factor} if self.clearance_factor!=1 else {}),**({"meshes":copy.deepcopy(self.meshes)} if self.meshes else {}),**({"inspections":copy.deepcopy(self.inspections)} if self.inspections else {})}

    @classmethod
    def from_dict(cls, data):
        if data.get("schema") != "wormlab.scene/1":
            raise ValueError("不支持的场景格式")
        return cls(data["id"], data["name"], data.get("description", ""),
                   [Anchor(a["id"], a.get("name", a["id"]), np.asarray(a["pose"], dtype=float), a.get("surface", "floor"), bool(a.get("surveyed", True))) for a in data["anchors"]],
                   data["initial_q_deg"], data.get("route", []), data["start_anchor"], data.get("obstacles", []),
                   bool(data.get("loop", True)), data.get("camera", {}), data.get("prop"), bool(data.get("legacy", False)),data.get("surfaces",{}),dict(data.get("tools") or {}),copy.deepcopy(data.get("holders") or []),copy.deepcopy(data.get("objects") or []),copy.deepcopy(data.get("sockets") or []),copy.deepcopy(data.get("wings") or []),copy.deepcopy(data.get("host")),copy.deepcopy(data.get("faults") or []),slots=copy.deepcopy(data.get("slots") or []),lighting=copy.deepcopy(data.get("lighting") or {}),unseen=copy.deepcopy(data.get("unseen") or []),clearance_factor=data.get("clearance_factor",1.),meshes=copy.deepcopy(data.get("meshes") or []),inspections=copy.deepcopy(data.get("inspections") or []),environment=str(data.get("environment") or ""))

    def clone(self):
        return SceneSpec.from_dict(self.to_dict())

    def prop_grasp_pose(self,end):
        if not self.prop:raise ValueError("场景没有展示牌")
        if "port_pose" in self.prop:
            port=np.asarray(self.prop["port_pose"],dtype=float)
            return port.copy() if end=="A" else port @ FLIP_B
        return np.asarray(self.prop["grasp_pose"],dtype=float).copy()

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def legacy_scene(config: RobotConfig):
    kin = Kinematics(config)
    a = transform(position=config["root_position_m"])
    b = kin.free_pose(config.home + np.deg2rad([5, 5, 5, -5, 5, -5, -5]), "A", a)
    a2 = kin.free_pose(config.home + np.deg2rad([10, 5, -5, 5, -5, 5, 5]), "B", b)
    return SceneSpec("legacy", "基础回归场景", "保留原有数学与执行回归测试", [Anchor("origin", "起点", a), Anchor("dock_b", "锚点 B", b @ FLIP_B), Anchor("dock_a", "锚点 A", a2)],
                     np.rad2deg(config.home).tolist(), ["dock_b", "dock_a"], "origin",
                     [{"type": "box", "position": [.32, .2, .3], "size": [.075, .075, .3], "name": "obstacle"}], False, legacy=True)


def scene_paths():
    return sorted((ROOT / "scenes").glob("*.json"))+sorted((ROOT / "scenes" / "user").glob("*.json"))


def load_scene(path,config=None):
    """A scene from its file, or from an asset: its folder or its manifest."""
    path=Path(path)
    if path.is_dir() or path.name=="manifest.json":
        from .assets import load_asset_scene
        return load_asset_scene(path,config=config)
    return SceneSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))
