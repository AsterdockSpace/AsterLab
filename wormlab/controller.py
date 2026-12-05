from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, field
import copy

import numpy as np

from .config import RobotConfig
from scipy.spatial.transform import Rotation

from .kinematics import inverse, pose_error, rotation_vector, transform, validate_pose
from .observation import SCHEMA, apply_local_delta
from .planning import PlanResult, execution_path_is_clear, plan, restore
from .posture import Posture, Weights, outward
from .backend import Backend, SimBackend
from .intent import EndPose, EndTwist, Grasp, Grip, JointDelta, JointTarget, PutDown, Refused, ReleaseWing, Resume, Stop, StowTool, Survey, TakeTool, Trajectory, Transfer, Ungrip, Verdict
from .scene import CollisionChecker, lights
from . import environment as places
from .scenarios import Anchor, FLIP_B, MAX_ANCHORS, SceneSpec, check_lighting, legacy_scene
from . import assist, space, tooling
from .objects import DAMAGE_RANGE_M, grasp_settings, insert_settings, seatings, where, wing_pose, wing_settings
from .viewing import camera_pose, find, measure, settings


@dataclass
class Execution:
    plan: PlanResult
    start_time: float
    settled_since: float | None = None
    docking_checked: bool = False
    max_lateral_error_m: float = 0.
    motion_stage: str = ""
    # A move that feels its way: what it may meet, the line it follows, how far it has yielded sideways
    # and the joint angles that amounts to, the greatest force met, and the force against it along the way.
    guard: dict | None = None
    origin: np.ndarray | None = None
    direction: np.ndarray | None = None
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    dq: np.ndarray = field(default_factory=lambda: np.zeros(7))
    peak_force_n: float = 0.
    curve: list = field(default_factory=list)


class Motion:
    """Joint rotation, arm sweep and arm momentum, measured from the simulated state.

    All are kept for the move in progress and since the scene was last reset.
    The sweep is the distance travelled by whichever point of the chain moves
    farthest in each step, in metres, the same measure the planner reports.

    Momentum is that of the whole arm in the world frame: linear momentum, and
    angular momentum about the supporting anchor. Whatever the arm is mounted
    on has to take up the opposite. ``peak`` is the largest magnitude reached
    and ``exchange`` the accumulated change, the momentum that had to be
    supplied and then taken back over the move.
    """

    def __init__(self):
        self.total_rotation=np.zeros(7);self.total_sweep=0.
        self.total_angular_exchange=0.;self.total_linear_exchange=0.
        self.angular=np.zeros(3);self.linear=np.zeros(3)
        self._q=None;self._chain=None
        self.begin()

    def begin(self,planned=None):
        """Start measuring a new move; ``planned`` is the planner's figure for it."""
        self.rotation=np.zeros(7);self.sweep=0.;self.planned=planned
        self.peak_angular=0.;self.peak_linear=0.;self.angular_exchange=0.;self.linear_exchange=0.

    def rebase(self):
        """The robot was placed, not moved: do not count the jump."""
        self._q=None

    def advance(self,q,chain,angular,linear):
        if self._q is not None:
            turned=np.abs(q-self._q);step=chain-self._chain;moved=float(np.sqrt((step*step).sum(axis=1).max()))
            self.rotation+=turned;self.total_rotation+=turned
            self.sweep+=moved;self.total_sweep+=moved
            step=angular-self.angular;change=float(np.sqrt(step @ step));self.angular_exchange+=change;self.total_angular_exchange+=change
            step=linear-self.linear;change=float(np.sqrt(step @ step));self.linear_exchange+=change;self.total_linear_exchange+=change
        self._q=q;self._chain=chain;self.angular=angular;self.linear=linear
        self.peak_angular=max(self.peak_angular,float(np.sqrt(angular @ angular)))
        self.peak_linear=max(self.peak_linear,float(np.sqrt(linear @ linear)))

    def report(self):
        planned=self.planned or {}
        return {"rotation_rad":self.rotation.tolist(),"sweep_m":self.sweep,
                "planned_rotation_rad":planned.get("rotation_rad"),"planned_sweep_m":planned.get("sweep_m"),
                "peak_angular_momentum_nms":self.peak_angular,"peak_linear_momentum_kgms":self.peak_linear,
                "angular_momentum_exchange_nms":self.angular_exchange,"linear_momentum_exchange_kgms":self.linear_exchange}

    def snapshot(self):
        return {"move_rotation_rad":self.rotation.tolist(),"move_sweep_m":self.sweep,
                "total_rotation_rad":self.total_rotation.tolist(),"total_sweep_m":self.total_sweep,
                "angular_momentum_nms":self.angular.tolist(),"linear_momentum_kgms":self.linear.tolist(),
                "move_peak_angular_momentum_nms":self.peak_angular,"move_peak_linear_momentum_kgms":self.peak_linear,
                "move_angular_momentum_exchange_nms":self.angular_exchange,"move_linear_momentum_exchange_kgms":self.linear_exchange,
                "total_angular_momentum_exchange_nms":self.total_angular_exchange,"total_linear_momentum_exchange_kgms":self.total_linear_exchange}


class Controller:
    """Execution and attachment supervisor.

    It reaches the robot only through a backend: reading its state, commanding
    its joints and working its clamps. ``physics`` is the model that state is
    shown on, and where the kinematics and the scene's furniture live.
    """
    # Integration steps per control period: 2 ms steps, supervised every 10 ms.
    CONTROL_STEPS=5

    def __init__(self, config: RobotConfig | None = None, scene: SceneSpec | None = None, environment: dict | None = None, backend: Backend | None = None):
        self.config = config or RobotConfig()
        self.scene = scene.clone() if scene else legacy_scene(self.config)
        self.backend = backend or SimBackend(self.config,self.scene)
        self.physics = self.backend.physics
        self.revision = 0
        self.events = []
        # What the robot stands on and under what gravity. These are settings
        # of the experiment, kept across resets.
        self.environment={"microgravity":False,"gravity_m_s2":float(np.linalg.norm(self.config["gravity_m_s2"])),
                          "floating_base":False,"host_mass_kg":float(self.config["host_mass_kg"])}
        # A scene that is a spacecraft is in orbit, floating free with the mass it says, unless told otherwise.
        if self.scene.host:self.environment.update(microgravity=True,floating_base=True,host_mass_kg=float(self.scene.host["mass_kg"]))
        # A scene that says which place it is in has that place's gravity and footing.
        if self.scene.environment:self.environment.update(places.physics(places.load(self.scene.environment),self.environment["host_mass_kg"]))
        if environment:self.environment.update(environment)
        # Whether a target driven by hand is helped onto an anchor's axis; a setting of the experiment, kept across resets.
        self.assist_on=False
        # Where the end camera's picture comes from, if anyone has said: whoever draws the simulation, or a real camera. Kept across resets.
        self.camera=None
        # What is being learned about the space round the robot, when that is being kept; knowledge of the place, kept across resets.
        self.space=None;self._space_time=-np.inf;self._space_noted=None
        # A model of the arm as it should be, watched beside the arm as it is; None when none is kept.
        self.shadow=None
        # Where the joints were commanded over the last moments, and the way back being taken along it after the shadow found the arm pushed.
        self._trail=deque();self._retreat=None
        # How candidate postures are weighed against each other; also a setting of the experiment.
        self.posture_weights=Weights()
        # A backend that only reports what was recorded brings its environment with it.
        if not self.backend.passive:self._apply_environment()
        self.reset()

    def _apply_environment(self):
        e=self.environment
        if not np.isfinite(e["gravity_m_s2"]) or e["gravity_m_s2"]<0:raise ValueError("重力加速度须为有限非负数")
        try:self.backend.set_environment(gravity=[0,0,0 if e["microgravity"] else -e["gravity_m_s2"]],floating=e["floating_base"],host_mass_kg=e["host_mass_kg"])
        except NotImplementedError as unsupported:raise Refused(str(unsupported)) from None

    def set_environment(self,**changes):
        """Change gravity or what the robot stands on, while the simulation runs."""
        self._commandable()
        unknown=set(changes)-set(self.environment)
        if unknown:raise ValueError("未知的环境设置："+"、".join(sorted(unknown)))
        previous=dict(self.environment);self.environment.update(changes)
        try:self._apply_environment()
        except Exception:
            self.environment=previous;self._apply_environment();raise
        self.event("environment_changed",**self.environment)

    def surroundings(self):
        """Where the scene is and how its light falls: the place, by id, and the azimuth and elevation the light comes from, degrees."""
        # Of the light the scene is drawn under: its own, or the lamps a model has where the scene says nothing of its light.
        place=places.of(self.scene);azimuth,elevation=places.angles(lights(self.scene.lighting,self.config.cad_model is not None)["direction"])
        return {"environment":place["id"],"name":place["name"],"azimuth_deg":azimuth,"elevation_deg":elevation,"elevation_range_deg":list(place["elevation_range_deg"])}

    def set_surroundings(self,environment=None,azimuth_deg=None,elevation_deg=None):
        """Put the scene in another place, or have its light come from another side, while the simulation runs.

        A place brings its sky, its ground, its gravity and its footing with it, and its own light unless angles are given. The light alone can
        be turned to any azimuth and to any elevation the place allows. The scene's data is changed, so recordings and a model made afresh agree.
        """
        self._commandable()
        now=self.surroundings()
        try:
            place=places.load(environment) if environment is not None else places.of(self.scene)
            if environment is not None and azimuth_deg is None and elevation_deg is None:lighting=places.light(place)
            else:lighting=places.light(place,now["azimuth_deg"] if azimuth_deg is None else azimuth_deg,now["elevation_deg"] if elevation_deg is None else elevation_deg)
        except (TypeError,ValueError) as wrong:raise Refused(str(wrong)) from None
        self.backend.surround(place["id"],lighting)
        if self.physics is not self.backend.physics:self.physics.surround(place["id"],lighting)
        self.scene.environment=place["id"];self.scene.lighting=check_lighting(lighting)
        if place["id"]!=now["environment"]:self.set_environment(**places.physics(place,self.environment["host_mass_kg"]))
        self.revision+=1;told=self.surroundings()
        self.event("surroundings_changed",**{key:(round(value,3) if isinstance(value,float) else value) for key,value in told.items() if key!="elevation_range_deg"})
        return told

    def set_posture_weights(self,weights):
        """Weigh postures differently, for plans made from now on."""
        if not isinstance(weights,Weights):raise ValueError("姿态权重格式无效")
        self.posture_weights=weights
        self.event("posture_weights_changed",**asdict(weights))

    @property
    def floating_host_mass(self):
        """Mass of the host while it floats free; None while it is held."""
        return self.environment["host_mass_kg"] if self.environment["floating_base"] else None

    def set_speed_limit(self,velocity_deg_s):
        """Fastest any joint may be commanded to turn, for plans made from now on."""
        if not np.isfinite(velocity_deg_s) or velocity_deg_s<=0:raise ValueError("关节最大速度须为有限正数")
        self.config.vmax=float(np.deg2rad(velocity_deg_s))
        self.event("speed_limit_changed",velocity_limit_deg_s=float(velocity_deg_s))

    def event(self,kind,**payload):
        self.events.append({"sim_time_s":round(self.backend.time,6),"kind":kind,**payload})

    # What a snapshot keeps of the controller itself, beside the physical state.
    SNAPSHOT=("support","anchors","anchor_ids","selected_anchor_id","phase","target","message","prop_held","_prop_offset","motion","last_execution","intent_source","object_held","grip","bad_anchors","standing_off")

    def capture(self):
        """Everything needed to show this instant again: the physical state, what stands where, and what the controller was doing."""
        backend=self.backend
        try:state=backend.capture()
        except NotImplementedError as unsupported:raise Refused(str(unsupported)) from None
        return {**state,"controller":{name:copy.deepcopy(getattr(self,name)) for name in self.SNAPSHOT},"tools":self.tools,"stored":[holder["tool"] for holder in self.scene.holders],"things":[(copy.deepcopy(item["at"]),copy.deepcopy(item["held"]),copy.deepcopy(item["pose"]),item["slot"]) for item in self.scene.objects],
                "time":backend.time,"tip":backend.tcp(self.free_end)[:3,3].copy()}

    def restore(self,snapshot):
        """Put a captured instant back, exactly. Nothing is simulated in doing so."""
        try:self.backend.restore(snapshot)
        except NotImplementedError as unsupported:raise Refused(str(unsupported)) from None
        for name,value in snapshot["controller"].items():setattr(self,name,copy.deepcopy(value))
        self._arrange(snapshot.get("tools",self.scene.tools),snapshot.get("stored",[holder["tool"] for holder in self.scene.holders]))
        for item,(at,held,pose,slot) in zip(self.scene.objects,snapshot.get("things",[])):item.update(at=copy.deepcopy(at),held=copy.deepcopy(held),pose=copy.deepcopy(pose),slot=slot)
        self._live_checker=None
        # A recorded sample says the rest itself.
        if self.backend.passive:self._adopt(self.backend.frame)

    def show_sample(self,index):
        """Stand at one sample of a recorded episode. Only for a backend that plays a recording back."""
        if not self.backend.passive:raise Refused("只有回放片段时才能跳到某个样本")
        self.backend.seek(index);self._adopt(self.backend.frame)

    def _arrangement(self):
        """Which work part is where: on the ends and in the holders."""
        return dict(self.scene.tools),[holder["tool"] for holder in self.scene.holders]

    def _arrange(self,carried,stored):
        """Put the work parts where they are said to be, without moving anything."""
        if (carried,stored)==self._arrangement():return
        self.scene.tools=dict(carried);self._live_checker=None
        for holder,name in zip(self.scene.holders,stored):holder["tool"]=name
        if self.backend.passive:self.physics.sync_tools();return
        try:self.backend.set_tools(self.scene.tools)
        except NotImplementedError as unsupported:raise Refused(str(unsupported)) from None

    def reset(self):
        # Parts that changed hands since the robot was set up go back where they were.
        if hasattr(self,"_setup"):self._arrange(*self._setup)
        else:self._setup=self._arrangement()
        # Things that were carried off go back to their seats.
        if not hasattr(self,"_homes"):self._homes=[(copy.deepcopy(item["pose"]),item["slot"]) for item in self.scene.objects]
        for item,(pose,slot) in zip(self.scene.objects,self._homes):item.update(at=None,held=None,pose=copy.deepcopy(pose),slot=slot)
        self.object_held={"A":None,"B":None};self.grip=None
        # Wings are stowed again; what each was last seen doing is forgotten.
        for wing in self.scene.wings:wing["angle_deg"]=0.
        self._wing_seen={}
        # Anchors found not to hold, to be walked round from then on.
        self.bad_anchors=set()
        # The anchor the docking assist is drawing a hand-driven target onto, if any.
        self.assist_anchor=None
        # Whether a person has taken over from a policy for the time being.
        self.takeover=False
        # Who took over, so that whoever did is the one to give the robot back.
        self.takeover_source=None
        # What whoever drives last made of going on: 0 carry on, .5 hold where it is, 1 back out of the mouth first and hold.
        self.standing_off=0.
        self._retreat=None;self._trail.clear()
        # The anchor being surveyed by the handover in hand, if it is one that finds out where its anchor is.
        self.surveying=None
        # Anchors that a handover found well off where the scene has them, and by how much: a scene to be surveyed again.
        self.anchors_off={}
        # Where anchors known only from a drawing have been seen to stand, by a camera or whoever looks: for helping a hand onto them, not for planning.
        self.sightings={}
        # Small online 6D pose refinements on surveyed anchors or sockets (e.g. under thermal drift).
        self.refinements={}
        # The anchor or socket whose tag the free end's camera is looking for, if any.
        self.sought=None
        self.backend.reset()
        self.motion=Motion();self._steps=0
        self.support = "A"
        self.anchors = {"A":self.scene.anchor(self.scene.start_anchor).mate("A"),"B":None}
        self.anchor_ids = {"A":self.scene.start_anchor,"B":None}
        self.selected_anchor_id = self.scene.route[0] if self.scene.route else self.scene.start_anchor
        self.phase = "IDLE"
        self.execution = None
        self.last_execution = None
        self.target = self.backend.tcp("B")
        self.physics.set_target(self.target)
        self.transfer = None
        self.transfer_stage = None
        self.transfer_started = None
        self.transfer_stable_since = None
        self.prop_held = None
        self._prop_offset = None
        self._jog_goal = None
        self._jog_velocity = np.zeros(7);self._jog_due=None
        self._jog_guard = None;self._jog_offset = np.zeros(6)
        self._live_checker = None
        self._hold_reason = None
        # Who asked for what, and who is driving the motion in hand.
        self.intents = Counter();self.last_intent = None;self._noted = None;self.intent_source = None
        self.physics.sync_anchors([self.scene.start_anchor])
        self.revision += 1
        self.message = "仿真已就绪：A 端支撑，B 端可运动"
        self.event("reset",source=self.backend.source)
        if self.backend.passive:self._adopt(self.backend.frame)

    def stand(self,support,anchor_id,q,tools=None,holders=None):
        """Begin again at rest in a posture, held by one end at an anchor: where a rehearsal on the ground takes up from what it was last told of the robot. Only on a backend that can be set up so.

        ``tools`` says which work part each end carries, ``holders`` which each holder keeps, by its id; with no word of the holders, a part
        said to be on an end is taken to have come out of the holder the scene keeps it in.
        """
        q=np.asarray(q,dtype=float)
        if support not in ("A","B") or q.shape!=(7,) or not self.config.in_limits(q):raise Refused("起始状态须给出支撑端和限位内的七个关节角")
        pose=self.scene.anchor(anchor_id).mate(support);free="B" if support=="A" else "A"
        self.reset()
        try:self.backend.stand(q,support,pose)
        except NotImplementedError as unsupported:raise Refused(str(unsupported)) from None
        self.support=support;self.anchors={support:pose,free:None};self.anchor_ids={support:anchor_id,free:None}
        self.target=self.backend.tcp(free);self.physics.set_target(self.target)
        self._live_checker=None;self.physics.sync_anchors([anchor_id]);self.revision+=1
        if tools is not None:
            carried={end:tools.get(end) for end in tooling.ENDS}
            if any(name is not None and name not in tooling.names() for name in carried.values()):raise Refused("起始状态里的作业部类型不存在")
            stored=[holder["tool"] for holder in self.scene.holders] if holders is None else [holders.get(holder["id"]) for holder in self.scene.holders]
            if holders is None:
                for name in carried.values():
                    if name is not None and name in stored:stored[stored.index(name)]=None
            self._arrange(carried,stored)
            if not self._checker().valid(q):raise Refused("起始状态下作业部与场景或机械臂的安全间隙不足")

    def _commandable(self,stopping=False):
        if self.backend.passive:raise Refused("回放后端只提供已录状态，不接受指令")
        # While the arm is taken back from what it ran into nothing else is asked of it, but it can always be told to stop.
        if self._retreat is not None and not stopping:raise Refused(self._retreat[0]+"；正在沿来路退回")

    def _adopt(self,row):
        """Take from a recorded sample what the controller would otherwise have decided itself."""
        self.support=row["support"];self.anchor_ids=dict(row["anchor_ids"])
        self.anchors={end:(self.scene.anchor(anchor_id).mate(end) if anchor_id else None) for end,anchor_id in self.anchor_ids.items()}
        self.phase=row["phase"];self.message=row["message"];self.prop_held=row["prop_held"];self.intent_source=row.get("intent_source")
        self.transfer_stage=row.get("transfer_stage")
        for index,item in enumerate(self.scene.objects):
            seen=row.get("objects",{}).get(item["id"])
            if seen:self.physics.place_object(index,seen["pose"]);self.object_held={**self.object_held,**({seen["held"]:item["id"]} if seen["held"] else {})}
        stored=row.get("holders",{})
        self._arrange(row.get("tools",self.scene.tools),[stored.get(holder["id"],holder["tool"]) for holder in self.scene.holders])
        self.environment=dict(row["environment"])
        self.target=np.asarray(row["target_world"],dtype=float);self.physics.set_target(self.target)
        self.physics.sync_anchors([anchor_id for end,anchor_id in self.anchor_ids.items() if row["attached"][end]])

    @property
    def free_end(self):
        return "B" if self.support == "A" else "A"

    @property
    def anchor(self):
        return self.anchors[self.support].copy()

    @property
    def attached(self):
        return self.backend.attached

    @property
    def time(self):
        """The backend's clock, s."""
        return self.backend.time

    def free_pose(self):
        """Where the measured joint angles put the free end, standing on the support's anchor."""
        return self.physics.kin.free_pose(self.backend.q,self.support,self.anchor)

    def prop_pose(self):
        """Where the display board is."""
        return self.physics.prop_pose()

    def _checker(self):
        """Clearance queries for the support and scene as they stand; kept until either changes."""
        if self._live_checker is None:
            self._live_checker=CollisionChecker(self.config,self.support,self.anchor,self.scene,payload=self._prop_offset)
        return self._live_checker

    def viewpoint(self,point,towards=None,distance=None,skip=0):
        """A pose for the free end from which its camera sees a point straight ahead from a set distance.

        ``towards`` is the line of sight wanted; left out, the point is
        looked at from the side the camera is on now. Poses are tried from
        the most wanted on, leaving out the first ``skip``. Returns the place
        in that order and the pose, or None when the arm can take up none of
        them clear of the scene with the point in plain sight.
        """
        self.require_idle()
        end=self.free_end;point=np.asarray(point,dtype=float);camera=camera_pose(self.config,end,self.backend.tcp(end))
        if point.shape!=(3,) or not np.isfinite(point).all():raise Refused("观察目标须为三个有限坐标")
        if towards is None:
            towards=point-camera[:3,3]
            if np.linalg.norm(towards)<1e-6:towards=camera[:3,2]
        towards=np.asarray(towards,dtype=float)
        if towards.shape!=(3,) or not np.isfinite(towards).all() or np.linalg.norm(towards)<1e-9:raise Refused("观察方向须为非零的三维向量")
        found=find(self.config,self.physics.kin,self._checker(),self.backend.q,self.support,self.anchor,end,point,towards,camera,distance,skip)
        return None if found is None else (found[0],found[1])

    @property
    def tools(self):
        """The work part each end carries, None for none."""
        return dict(self.scene.tools)

    def mount_tool(self,end,name):
        """Fit a work part to an end, or take it off with None.

        This sets the robot up, at rest, as editing an anchor sets the scene
        up. It is not a simulated exchange at a tool holder.
        """
        self._commandable()
        if end not in tooling.ENDS:raise Refused("未知端点")
        if name is not None and name not in tooling.names():raise Refused("作业部类型不存在："+str(name))
        if self.phase not in ("IDLE","HELD"):raise Refused("请停止运动后换装作业部")
        if self.object_held[end]:raise Refused("抓手内仍有物体")
        previous=self.scene.tools[end]
        if previous==name:return
        def fit(part):
            self.scene.tools[end]=part;self._live_checker=None
            try:self.backend.set_tools(self.scene.tools)
            except NotImplementedError as unsupported:raise Refused(str(unsupported)) from None
        fit(name)
        if not self._checker().valid(self.backend.q):
            fit(previous);raise Refused("当前姿态下无法安装该作业部：与场景或机械臂的安全间隙不足")
        self.revision+=1;self._setup=self._arrangement()
        title=None if name is None else tooling.catalogue()["tools"][name]["title"]
        self.message=f"{end} 端已装上{title}" if name else f"{end} 端的作业部已卸下"
        self.event("tool_mounted",end=end,tool=name,previous=previous)

    def holder(self,holder_id):
        """A tool holder of the scene, by its id."""
        for holder in self.scene.holders:
            if holder["id"]==holder_id:return holder
        raise Refused("工具座不存在："+str(holder_id))

    def coupling(self,holder_id,standoff=0.):
        """Where the free end's docking interface must be for its mounting face to stand at a holder, or ``standoff`` short of it along the holder's axis.

        Returns that pose and the joint to keep still on the way: the one
        that only turns the docking interface, so that the six others settle
        where the mounting face is, roll included.
        """
        end=self.free_end;mount=np.asarray(self.holder(holder_id)["pose"],dtype=float).copy()
        mount[:3,3]-=float(standoff)*mount[:3,2]
        return tooling.tcp_for_mount(self.physics.kin,end,mount,self.backend.q),tooling.roll_joint(end)

    def coupling_status(self,holder_id):
        """How the free end's mounting face stands to a holder: offsets along and across its axis, and the angles between their axes and about them."""
        end=self.free_end;pose=np.asarray(self.holder(holder_id)["pose"],dtype=float);limits=tooling.coupling_settings(self.config)
        # Where the joint angles put the mounting face, moved by as much as the end is measured to stand off where they put it.
        mount=self.backend.tcp(end) @ inverse(self.free_pose()) @ tooling.mount_pose(self.physics.kin,self.backend.q,self.support,self.anchor,end)
        offset=mount[:3,3]-pose[:3,3];along=float(offset @ pose[:3,2]);turn=rotation_vector(pose[:3,:3].T @ mount[:3,:3])
        status={"end":end,"holder":holder_id,"along_m":along,"across_m":float(np.linalg.norm(offset-along*pose[:3,2])),
                "axis_rad":float(np.arccos(np.clip(mount[:3,2] @ pose[:3,2],-1,1))),"roll_rad":float(abs(turn[2])),
                "still":bool(np.max(np.abs(self.backend.qvel))<np.deg2rad(limits["still_deg_s"]))}
        status["seated"]=bool(abs(along)<=limits["position_tolerance_m"] and status["across_m"]<=limits["position_tolerance_m"]
                              and status["axis_rad"]<=np.deg2rad(limits["axis_tolerance_deg"]) and status["roll_rad"]<=np.deg2rad(limits["roll_tolerance_deg"]))
        return status

    def exchange_tool(self,holder_id,take):
        """Pass a work part between a holder and the free end standing at it: taken from the holder, or left in it."""
        self.require_idle()
        end=self.free_end;holder=self.holder(holder_id);carried=self.scene.tools[end];stored=holder["tool"]
        if self.prop_held==end:raise Refused("活动末端正在握持展示牌")
        if self.object_held[end]:raise Refused("抓手内仍有物体")
        if take and carried is not None:raise Refused(f"{end} 端已安装作业部")
        if take and stored is None:raise Refused(f"{holder['name']} 为空")
        if not take and carried is None:raise Refused(f"{end} 端未安装作业部")
        if not take and stored is not None:raise Refused(f"{holder['name']} 内已有作业部")
        status=self.coupling_status(holder_id)
        if not status["seated"]:
            raise Refused(f"{end} 端的安装面未对正 {holder['name']}：沿轴 {status['along_m']*1000:.1f} mm，偏轴 {status['across_m']*1000:.1f} mm，轴线 {np.rad2deg(status['axis_rad']):.1f}°，滚转 {np.rad2deg(status['roll_rad']):.1f}°")
        if not status["still"]:raise Refused("关节尚未停稳")
        name=stored if take else carried
        self.scene.tools[end]=name if take else None;holder["tool"]=None if take else name
        self._live_checker=None;self.revision+=1
        try:self.backend.set_tools(self.scene.tools)
        except NotImplementedError as unsupported:raise Refused(str(unsupported)) from None
        title=tooling.catalogue()["tools"][name]["title"]
        self.message=f"{end} 端已从 {holder['name']} 取下{title}" if take else f"{end} 端已把{title}放回 {holder['name']}"
        self.event("tool_taken" if take else "tool_stowed",end=end,holder=holder_id,tool=name,**{key:status[key] for key in ("along_m","across_m","axis_rad","roll_rad")})

    # ---- solar wings

    def wing(self,wing_id):
        """A solar wing of the scene, by its id."""
        for wing in self.scene.wings:
            if wing["id"]==wing_id:return wing
        raise Refused("太阳翼不存在："+str(wing_id))

    def _watch_wings(self,now):
        """Keep up with where each wing stands, for planning round it, and since when it has stood still."""
        found=self.backend.wings
        for wing in self.scene.wings:
            angle=float(np.rad2deg(found[wing["id"]]["angle_rad"]));seen=self._wing_seen.get(wing["id"])
            if seen is None or abs(angle-seen[0])>.2:self._wing_seen[wing["id"]]=(angle,now)
            if abs(angle-wing["angle_deg"])>1.:
                wing["angle_deg"]=angle;self._live_checker=None;self.revision+=1

    def wing_status(self,wing_id):
        """How a wing stands: how far it has unfolded, whether it was released and has latched, and whether it has come to a stop short of open."""
        wing=self.wing(wing_id);found=self.backend.wings[wing_id];limits=wing_settings(self.config)
        angle=float(np.rad2deg(found["angle_rad"]));seen=self._wing_seen.get(wing_id,(angle,self.backend.time))
        return {"wing":wing_id,"angle_deg":angle,"deployed_deg":wing["deployed_deg"],"released":bool(found["released"]),"latched":bool(found["latched"]),
                "stalled":bool(found["released"] and not found["latched"] and self.backend.time-seen[1]>=limits["stall_s"])}

    def release_wing(self,wing_id):
        """Let a stowed wing go. It unfolds under its own spring; nothing of the robot moves."""
        self._commandable();wing=self.wing(wing_id)
        if self.phase!="IDLE":raise Refused("机械臂运动期间不可释放太阳翼")
        if self.backend.wings[wing_id]["released"]:raise Refused(f"{wing['name']} 已经释放")
        try:self.backend.release_wing(wing_id)
        except NotImplementedError as unsupported:raise Refused(str(unsupported)) from None
        self._wing_seen[wing_id]=(float(np.rad2deg(self.backend.wings[wing_id]["angle_rad"])),self.backend.time)
        self.message=f"{wing['name']} 已释放，由自身弹簧驱动展开";self.event("wing_released",wing=wing_id)

    def wing_push(self,wing_id,along=None):
        """Where to push a wing to help it open: a point on the back of its panel, and the way the panel moves there."""
        wing=self.wing(wing_id);frame=wing_pose(wing,np.rad2deg(self.backend.wings[wing_id]["angle_rad"]))
        along=(wing.get("push_along_m") or wing["length_m"]*2/3) if along is None else float(along)
        return (frame @ np.r_[along+.012,-wing["thickness_m"]/2,0,1.])[:3],frame[:3,1].copy()

    def straight_pose(self,direction,distance):
        """Where the free end's docking interface is after a straight move of this length this way, turned as it now stands; and the joint to keep still."""
        direction=np.asarray(direction,dtype=float);pose=self.free_pose()
        pose[:3,3]+=float(distance)*direction/max(float(np.linalg.norm(direction)),1e-9)
        return pose,tooling.roll_joint(self.free_end)

    # ---- putting a plug into a socket

    def outlet(self,socket_id):
        """A socket of the scene, by its id."""
        for socket in self.scene.sockets:
            if socket["id"]==socket_id:return socket
        raise Refused("插座不存在："+str(socket_id))

    def _plug(self):
        """The free end, if it carries the plug tool."""
        end=self.free_end
        if self.scene.tools[end]!="plug":raise Refused("活动端未安装插拔工具")
        return end

    def insertion_pose(self,socket_id,depth=0.,roll_deg=0.):
        """Where the free end's docking interface must be for the tip of its plug to stand ``depth`` into a socket, where the scene has the socket; a negative depth is short of its mouth.

        A plug is round: ``roll_deg`` turns the end about the socket's axis,
        for a way of standing there that the arm can take up. Returns the
        pose and the joint to keep still on the way, as for ``coupling``.
        """
        end=self._plug();socket=self.outlet(socket_id);turn=np.deg2rad(roll_deg)
        rz=transform(np.array([[np.cos(turn),-np.sin(turn),0],[np.sin(turn),np.cos(turn),0],[0,0,1.]]))
        mount=np.asarray(socket["pose"],dtype=float) @ rz @ transform(position=[0,0,float(depth)-tooling.catalogue()["tools"]["plug"]["tip_m"]])
        return tooling.tcp_for_mount(self.physics.kin,end,mount,self.backend.q),tooling.roll_joint(end)

    def withdrawal_pose(self,socket_id):
        """Where the free end's docking interface is to go for its plug to come straight out of a socket, turned as the end now stands.

        After a plug has been pushed aside or has stuck, the end no longer
        stands quite as planned. It is drawn back along the socket's axis
        from where it is, to as far short of the mouth as an insertion starts.
        """
        end=self._plug();socket=self.outlet(socket_id);limits=insert_settings(self.config);status=self.insertion_status(socket_id)
        pose=self.free_pose();pose[:3,3]-=(status["depth_m"]+limits["standoff_m"])*np.asarray(socket["pose"],dtype=float)[:3,2]
        return pose,tooling.roll_joint(end)

    def insertion_status(self,socket_id):
        """How the free end's plug stands to a socket: by the scene and the measured end, how deep and how far off the axis; by the socket itself, whether its latch has caught."""
        end=self._plug();socket=self.outlet(socket_id);limits=insert_settings(self.config)
        apart=inverse(np.asarray(socket["pose"],dtype=float)) @ self._tip(end);found=self.backend.sockets.get(socket_id,{})
        return {"end":end,"socket":socket_id,"depth_m":float(apart[2,3]),"across_m":float(np.linalg.norm(apart[:2,3])),"axis_rad":float(np.arccos(np.clip(apart[2,2],-1,1))),
                "wanted_m":socket["depth_m"]-.001,"latched":bool(found.get("latched",False)),"still":bool(np.max(np.abs(self.backend.qvel))<np.deg2rad(limits["still_deg_s"] if "still_deg_s" in limits else 2.))}

    # ---- taking hold of things

    def thing(self,object_id):
        """An object of the scene that can be gripped, by its id."""
        for item in self.scene.objects:
            if item["id"]==object_id:return item
        raise Refused("物体不存在："+str(object_id))

    def _gripper(self):
        """The free end, if it carries a gripper."""
        end=self.free_end
        if self.scene.tools[end]!="gripper" or self.backend.jaws[end] is None:raise Refused("活动端未安装抓手")
        return end

    def _tip(self,end):
        """The working point of an end's work part as measured. For the free end: where the joint angles put it, moved by as much as the end is measured to stand off where they put it."""
        if end!=self.free_end:return self.tool_tip(end)
        return self.backend.tcp(end) @ inverse(self.free_pose()) @ self.tool_tip(end)

    def grasp_pose(self,object_id,standoff=0.,turned=False):
        """Where the free end's docking interface must be for its gripper to stand at an object's handle, or ``standoff`` short of it.

        Two fingers hold a bar either way round: ``turned`` gives the other
        way. Returns the pose and the joint to keep still on the way, as for
        ``coupling``.
        """
        end=self._gripper();item=self.thing(object_id);tip_m=tooling.catalogue()["tools"]["gripper"]["tip_m"]
        grasp=self.backend.object_pose(object_id) @ np.asarray(item["handle"]["pose"],dtype=float)
        if turned:grasp=grasp @ np.diag([-1.,-1.,1.,1.])
        mount=grasp @ transform(position=[0,0,-float(standoff)-tip_m])
        return tooling.tcp_for_mount(self.physics.kin,end,mount,self.backend.q),tooling.roll_joint(end)

    def slot(self,slot_id):
        """A slot of the scene an object can be seated in, by its id."""
        for slot in self.scene.slots:
            if slot["id"]==slot_id:return slot
        raise Refused("槽位不存在："+str(slot_id))

    def slot_holder(self,slot_id):
        """The id of the object whose seat a slot is, None if the slot is free."""
        self.slot(slot_id)
        return next((item["id"] for item in self.scene.objects if item["slot"]==slot_id),None)

    def _seat(self,item,slot,pose=None):
        """The way of sitting at its seat, or in a slot, that an object is nearest to at a pose, and how far off it is: (seat pose, m, rad)."""
        options=seatings(item,item["pose"] if slot is None else self.slot(slot)["pose"])
        if pose is None:return options[0],0.,0.
        errors=[pose_error(pose,option) for option in options];best=int(np.argmin([error[0]+error[1] for error in errors]))
        return options[best],errors[best][0],errors[best][1]

    def seat_pose(self,object_id,standoff=0.,slot=None,turned=False):
        """Where the free end's docking interface must be for the object it carries to stand on its seat, or in a slot, or ``standoff`` short of that along the gripper's axis.

        ``turned`` puts an object that sits as well half way round down that way.
        """
        end=self._gripper();item=self.thing(object_id)
        if not item["held"] or item["held"]["end"]!=end:raise Refused("活动端未夹持该物体")
        options=seatings(item,item["pose"] if slot is None else self.slot(slot)["pose"])
        if turned and len(options)<2:raise Refused(f"{item['name']} 仅有一种放置方式")
        seat=options[1 if turned else 0]
        mount=np.asarray(seat,dtype=float) @ inverse(np.asarray(item["held"]["offset"],dtype=float)) @ transform(position=[0,0,-float(standoff)])
        return tooling.tcp_for_mount(self.physics.kin,end,mount,self.backend.q),tooling.roll_joint(end)

    def grip_status(self,object_id):
        """How the free end's gripper stands to an object's handle: offsets along and across its axis, the angle between the axes, and the angle about them, either way round counting as none."""
        end=self._gripper();item=self.thing(object_id);limits=grasp_settings(self.config)
        apart=inverse(self.backend.object_pose(object_id) @ np.asarray(item["handle"]["pose"],dtype=float)) @ self._tip(end);turn=rotation_vector(apart[:3,:3])
        status={"end":end,"object":object_id,"along_m":float(apart[2,3]),"across_m":float(np.linalg.norm(apart[:2,3])),"axis_rad":float(np.linalg.norm(turn[:2])),
                "roll_rad":float(abs((turn[2]+np.pi/2)%np.pi-np.pi/2)),"still":bool(np.max(np.abs(self.backend.qvel))<np.deg2rad(limits["still_deg_s"]))}
        status["aligned"]=bool(abs(status["along_m"])<=limits["position_tolerance_m"] and status["across_m"]<=limits["position_tolerance_m"]
                               and status["axis_rad"]<=np.deg2rad(limits["axis_tolerance_deg"]) and status["roll_rad"]<=np.deg2rad(limits["roll_tolerance_deg"]))
        return status

    def object_status(self,object_id):
        """Where an object is: its pose, who carries it, how far it is from its seat, and for one that is carried, how far it has slipped in the gripper since it was taken."""
        item=self.thing(object_id);pose=self.backend.object_pose(object_id);limits=grasp_settings(self.config)
        _,offset,angle=self._seat(item,None,pose)
        status={"object":object_id,"pose":pose.tolist(),"held":item["held"]["end"] if item["held"] else None,"seated":item["held"] is None and item["at"] is None,"slot":item["slot"],"faulty":item["faulty"],
                "seat_error_m":offset,"seat_error_rad":angle,"at_seat":bool(offset<=limits["seat_tolerance_m"] and angle<=np.deg2rad(limits["axis_tolerance_deg"]))}
        if item["held"]:
            now=inverse(self._tip(item["held"]["end"])) @ pose;jaw=self.backend.jaws[item["held"]["end"]]
            status["slip_m"],status["slip_rad"]=pose_error(now,np.asarray(item["held"]["taken"],dtype=float))
            status["grip_force_n"]=jaw["force_n"] if jaw else 0.
        return status

    def grip_object(self,object_id):
        """Close the free end's gripper on an object's handle. The object is carried once the fingers are found to hold it."""
        self.require_idle()
        end=self._gripper();item=self.thing(object_id);jaw=self.backend.jaws[end]
        if self.object_held[end]:raise Refused("抓手内已有物体")
        if item["held"]:raise Refused(f"{item['name']} 正被另一端夹持")
        if jaw["state"]!="open":raise Refused("抓手未张开")
        status=self.grip_status(object_id)
        if not status["aligned"]:
            raise Refused(f"抓手未对正 {item['name']} 的把手：沿轴 {status['along_m']*1000:.1f} mm，偏轴 {status['across_m']*1000:.1f} mm，轴线 {np.rad2deg(status['axis_rad']):.1f}°，滚转 {np.rad2deg(status['roll_rad']):.1f}°")
        if not status["still"]:raise Refused("关节尚未停稳")
        self.backend.hold()
        self._jog_guard=None;self._jog_offset[:]=0;self._jog_lock=None;self.backend.grip(end)
        self.grip={"end":end,"object":object_id,"stage":"closing","since":self.backend.time,"steady":None}
        self.phase="GRIPPING";self.message=f"抓手对正 {item['name']} 的把手，正在合拢"
        self.event("grip_requested",end=end,object=object_id,**{key:status[key] for key in ("along_m","across_m","axis_rad","roll_rad")})

    def release_object(self,slot=None):
        """Open the free end's gripper. What it carries stays where it is: held by its seat if it stands on it, free otherwise.

        ``slot`` makes a free slot it has been brought to its seat from now on.
        """
        self.require_idle()
        end=self._gripper();object_id=self.object_held[end];jaw=self.backend.jaws[end];seated=None
        if object_id is None and jaw["state"]=="open":raise Refused("抓手已张开，内无物体")
        if slot is not None:
            if object_id is None:raise Refused("抓手内无可放入槽位的物体")
            item=self.thing(object_id);place=self.slot(slot);limits=grasp_settings(self.config)
            if self.slot_holder(slot) not in (None,object_id):raise Refused(f"{place['name']} 内已有 {self.thing(self.slot_holder(slot))['name']}")
            seat,offset,angle=self._seat(item,slot,self.backend.object_pose(object_id))
            if offset>limits["seat_tolerance_m"] or angle>np.deg2rad(limits["axis_tolerance_deg"]):raise Refused(f"{item['name']} 未对正 {place['name']}：偏差 {offset*1000:.1f} mm / {np.rad2deg(angle):.1f}°")
            item["pose"]=seat.tolist();item["slot"]=slot
            self.event("object_seated",object=object_id,slot=slot,position_error_m=offset,orientation_error_rad=angle)
        if object_id is not None:
            item=self.thing(object_id);status=self.object_status(object_id);seated=status["at_seat"]
            if seated:
                # Seated the way it was put down, which for an object that sits as well half way round may be the other way.
                seat,_,_=self._seat(item,None,self.backend.object_pose(object_id));item["pose"]=seat.tolist()
                try:self.backend.reseat(object_id,seat)
                except NotImplementedError as unsupported:raise Refused(str(unsupported)) from None
            self.backend.let_go(object_id,seated)
            item["held"]=None;item["at"]=None if seated else status["pose"]
            self.object_held[end]=None;self._live_checker=None;self.revision+=1
        self.backend.hold()
        self._jog_guard=None;self._jog_offset[:]=0;self._jog_lock=None;self.backend.ungrip(end)
        self.grip={"end":end,"object":object_id,"stage":"opening","since":self.backend.time,"seated":seated}
        self.phase="GRIPPING";self.message="抓手正在张开"

    #: How long the fingers must be found holding before the object is carried, and how long finding that may take.
    GRIP_CONFIRM_S=.25
    GRIP_TIMEOUT_S=3.

    def _gripping(self,now):
        """Closing on a handle and making sure of the hold, or opening."""
        grip=self.grip;end=grip["end"];jaw=self.backend.jaws[end];spec=tooling.catalogue()["tools"]["gripper"]["jaw"]
        travel=spec["open_m"]/spec["speed_m_s"]+self.GRIP_TIMEOUT_S
        if grip["stage"]=="opening":
            if jaw["state"]=="open":
                self.phase="IDLE";self.grip=None;self.message="抓手已张开"
                if grip["object"]:self.event("object_released",end=end,object=grip["object"],seated=grip["seated"])
            elif now-grip["since"]>travel:self.stop("抓手张开超时")
            return
        item=self.thing(grip["object"])
        if grip["stage"]=="closing":
            if jaw["state"]=="empty":
                self.event("grip_failed",end=end,object=grip["object"],reason="empty")
                self.backend.ungrip(end);self.stop("抓手合拢后未夹持到物体")
            elif jaw["state"]=="gripping":grip.update(stage="confirming",since=now,steady=None)
            elif now-grip["since"]>travel:self.stop("抓手合拢超时")
            return
        holding=jaw["state"]=="gripping" and abs(jaw["force_n"]-spec["grip_force_n"])<=spec["force_tolerance_n"]
        status=self.grip_status(grip["object"])
        if holding and status["aligned"] and status["still"]:
            if grip["steady"] is None:grip["steady"]=now
            if now-grip["steady"]>=self.GRIP_CONFIRM_S:
                self.backend.carry(end,grip["object"])
                # For planning, the object goes with the mounting face from where it stood; what the gripper measures of it is kept to tell slipping by.
                mount=tooling.mount_pose(self.physics.kin,self.backend.q,self.support,self.anchor,end)
                item["held"]={"end":end,"offset":(inverse(mount) @ where(item)).tolist(),"taken":(inverse(self._tip(end)) @ self.backend.object_pose(grip["object"])).tolist()}
                item["at"]=None;self.object_held[end]=grip["object"];self._live_checker=None;self.revision+=1
                self.phase="IDLE";self.grip=None;self.message=f"已抓住 {item['name']}：夹持力 {jaw['force_n']:.1f} N"
                self.event("object_gripped",end=end,object=item["id"],force_n=jaw["force_n"],opening_m=jaw["opening_m"],**{key:status[key] for key in ("along_m","across_m","axis_rad","roll_rad")})
        else:grip["steady"]=None
        if self.phase=="GRIPPING" and now-grip["since"]>self.GRIP_TIMEOUT_S:self.stop("夹持确认超时")

    def tool_tip(self,end=None):
        """The working point of the part an end carries, +Z out along the part; None if it carries none. The free end unless another is named."""
        end=end or self.free_end;name=self.scene.tools[end]
        return None if name is None else tooling.tip_pose(self.physics.kin,self.backend.q,self.support,self.anchor,end,name)

    def toolpoint(self,point,towards=None,standoff=None,skip=0):
        """A pose for the free end that brings its work part to bear on a point: the part pointing straight at it, its working point a set distance short.

        The end is turned over for this, the docking interface facing away.
        ``towards`` is the direction the part is to point in; left out, it
        comes at the point from the side it is on now. Poses are tried as
        for ``viewpoint``. The roll of the part about its own axis is not
        settled here.
        """
        self.require_idle()
        end=self.free_end;name=self.scene.tools[end];point=np.asarray(point,dtype=float);limits=tooling.aim_settings(self.config)
        if name is None:raise Refused("活动端未安装作业部")
        if point.shape!=(3,) or not np.isfinite(point).all():raise Refused("目标须为三个有限坐标")
        tip=self.tool_tip(end)
        if towards is None:
            towards=point-tip[:3,3]
            if np.linalg.norm(towards)<1e-6:towards=tip[:3,2]
        towards=np.asarray(towards,dtype=float)
        if towards.shape!=(3,) or not np.isfinite(towards).all() or np.linalg.norm(towards)<1e-9:raise Refused("方向须为非零的三维向量")
        found=find(self.config,self.physics.kin,self._checker(),self.backend.q,self.support,self.anchor,end,point,towards,tip,
                   limits["standoff_m"] if standoff is None else standoff,skip,frame=tooling.tip_in_tcp(self.physics.kin,end,name),tilt_max_deg=limits["tilt_max_deg"])
        return None if found is None else (found[0],found[1])

    def tool_aim(self,point):
        """How the free end's work part stands to a point: how far its working point is from it, how far off its axis the point lies, and whether the arm is at rest."""
        end=self.free_end;tip=self.tool_tip(end);limits=tooling.aim_settings(self.config)
        if tip is None:raise Refused("活动端未安装作业部")
        line=np.asarray(point,dtype=float)-tip[:3,3];distance=float(np.linalg.norm(line))
        return {"end":end,"tool":self.scene.tools[end],"distance_m":distance,
                "off_axis_rad":0. if distance<1e-9 else float(np.arccos(np.clip(line @ tip[:3,2]/distance,-1,1))),
                "still":bool(np.max(np.abs(self.backend.qvel))<np.deg2rad(limits["still_deg_s"]))}

    def findings(self):
        """The damaged cells the free end's camera has in plain view, close enough to make out: their ids."""
        found=[]
        for fault in self.scene.faults:
            if fault["kind"]!="cell_damage":continue
            seen=self.sight(fault["point"])
            if seen["in_view"] and seen["blocked_by"] is None and seen["distance_m"]<=DAMAGE_RANGE_M:found.append(fault["id"])
        return found

    def sight(self,point):
        """What the free end's camera makes of a point as things stand: where it falls in the image, how far off it is, what is in the way, and whether the arm is at rest."""
        end=self.free_end;point=np.asarray(point,dtype=float);limits=settings(self.config)
        camera=camera_pose(self.config,end,self.backend.tcp(end));seen=measure(self.config,camera,point)
        blocker,along=self._checker().sightline(self.backend.q,camera[:3,3],point,end)
        hidden=blocker is not None and along<seen["distance_m"]-limits["clear_before_target_m"]
        seen.update(end=end,blocked_by=blocker if hidden else None,still=bool(np.max(np.abs(self.backend.qvel))<np.deg2rad(limits["still_deg_s"])))
        return seen

    def submit(self,intent):
        """The one way in for a request, whoever makes it. Says whether it was taken up, and if not, why."""
        try:
            self._commandable(stopping=isinstance(intent,Stop))
            taken=self._carry_out(intent)
            verdict=Verdict(True) if taken is not False else Verdict(False,self.message)
        except Refused as refusal:
            verdict=Verdict(False,str(refusal),refused=True)
        kind=type(intent).__name__
        self.intents[intent.source,kind,verdict.accepted]+=1
        note={"source":intent.source,"intent":kind,"accepted":verdict.accepted,"reason":verdict.reason}
        # A hand-driven target asks many times a second: note it when what happens to it changes. A refusal that only
        # comes again is counted on the note already made, with when it last came, so that none goes unrecorded.
        if not intent.continuous or (not verdict.accepted and note!=self.last_intent):self.event("intent",**note);self._noted=self.events[-1]
        elif not verdict.accepted and self._noted is not None:self._noted.update(repeats=self._noted.get("repeats",0)+1,until_s=round(self.backend.time,6))
        self.last_intent=note
        if verdict.accepted and not isinstance(intent,(Stop,Resume)):self.intent_source=intent.source
        return verdict

    def _carry_out(self,intent):
        if isinstance(intent,EndPose):return self.jog_to(self.within_reach(intent.pose) if intent.led else intent.pose,intent.orientation,intent.within_s,intent.guard,intent.lock)
        if isinstance(intent,EndTwist):return self.jog_twist(intent.linear,intent.angular,intent.duration_s,intent.orientation)
        if isinstance(intent,JointTarget):return self.jog_joints(intent.q)
        if isinstance(intent,JointDelta):
            heading=self._jog_goal if self.phase=="JOGGING" and self._jog_goal is not None else self.backend.desired
            return self.jog_joints(heading+np.asarray(intent.dq,dtype=float))
        if isinstance(intent,Trajectory):
            if not intent.checked:return self.execute(intent.plan,intent.guard)
            self._check_execution_start(intent.plan);return self._start_execution(intent.plan,intent.guard)
        if isinstance(intent,Transfer):return self.request_transfer(intent.anchor_id)
        if isinstance(intent,Survey):return self.request_survey(intent.anchor_id)
        if isinstance(intent,Grasp):return self.grasp_prop()
        if isinstance(intent,PutDown):return self.put_down_prop()
        if isinstance(intent,ReleaseWing):return self.release_wing(intent.wing)
        if isinstance(intent,Grip):return self.grip_object(intent.object)
        if isinstance(intent,Ungrip):return self.release_object(intent.slot)
        if isinstance(intent,TakeTool):return self.exchange_tool(intent.holder,take=True)
        if isinstance(intent,StowTool):return self.exchange_tool(intent.holder,take=False)
        if isinstance(intent,Stop):return self.stop(intent.reason)
        if isinstance(intent,Resume):return self.resume()
        raise Refused("未知的意图："+type(intent).__name__)

    def set_target(self,target):
        if self.phase in ("MOVING","TRANSFER"):
            raise Refused("运动或交接期间不能修改目标")
        self.target = validate_pose(target).copy()
        self.physics.set_target(self.target)

    def plan_target(self,target=None,orientation=True,cancel=None,lock=None,line=False,onward=None,pace=1.):
        self.require_idle()
        target = self.target if target is None else validate_pose(target)
        return plan(self.config,self.backend.q,target,self.support,self.anchor,orientation=orientation,cancel=cancel,scene=self.scene,payload=self._prop_offset,host_mass_kg=self.floating_host_mass,host_offset=self.host_offset(),weights=self.posture_weights,gravity=self.gravity(),lock=lock,line=line,onward=onward,pace=pace)

    def gravity(self):
        """The pull the arm stands under, in the scene's frame, m/s²; nothing in orbit."""
        e=self.environment
        return np.array([0.,0.,0. if e["microgravity"] else -e["gravity_m_s2"]])

    def host_offset(self):
        """How far the host stands turned from its initial attitude, as a rotation vector; the same in its frame and the world's."""
        return rotation_vector(self.backend.host_pose()[:3,:3])

    def host_turn_wanted(self):
        """The turn that would bring a free-floating host back to its initial attitude, as a rotation vector in its own frame."""
        if not self.environment["floating_base"]:raise Refused("基座固定时无偏转，无需回正")
        return -self.host_offset()

    def plan_restore(self,cancel=None):
        """One closed motion of the arm that turns the host back towards its initial attitude."""
        self.require_idle()
        return restore(self.config,self.backend.q,self.host_turn_wanted(),self.support,self.anchor,host_mass_kg=self.floating_host_mass,cancel=cancel,scene=self.scene,payload=self._prop_offset)

    def preview_task(self,steps,*,max_drift_deg=1.,auto_stabilize=False):
        """Roll a candidate list of task steps through the L5 physical world model before execution."""
        from .world_model import WorldModel,stabilize_steps
        holders={h["id"]:h["tool"] for h in self.scene.holders}
        offset=self.host_offset() if self.environment["floating_base"] else np.zeros(3)
        if auto_stabilize:
            return stabilize_steps(self.config,self.scene,self.environment,self.backend.q,self.support,self.anchor_ids[self.support],steps,
                                   tools=self.tools,holders=holders,host_offset=offset,max_drift_deg=max_drift_deg)
        report=WorldModel(self.config,self.scene,self.environment).rollout(
            self.backend.q,self.support,self.anchor_ids[self.support],steps,
            tools=self.tools,holders=holders,host_offset=offset,max_drift_deg=max_drift_deg,
        )
        return list(steps),report

    def require_idle(self):
        self._commandable()
        if self.phase != "IDLE":
            raise Refused("当前阶段不能启动新动作："+self.phase)
        if sum(self.attached.values()) != 1:
            raise Refused("关节运动需要且只能有一个已固定的支撑端")
        if not self.attached.get(self.support,False) or self.anchors[self.support] is None:
            raise Refused("支撑参考系与锚点状态不一致")

    def execute(self,result: PlanResult,guard=None):
        self._check_execution_start(result)
        if not execution_path_is_clear(self.config, result, self.anchor, self.scene, self._prop_offset):
            raise Refused("执行前轨迹复检失败")
        self._start_execution(result,guard)

    def _free_lock_open(self):
        """The free end may move only once its lock has let go of the anchor completely."""
        if self.backend.clamps[self.free_end]["state"]!="released":
            raise Refused("活动端锁紧机构尚未完全松开")

    def _check_execution_start(self, result):
        self.require_idle()
        self._free_lock_open()
        if not result.success or result.trajectory is None:
            raise Refused("无可执行的有效规划")
        if result.support != self.support:
            raise Refused("规划支撑端已经变化，请重新规划")
        if "docking_anchor_id" in result.diagnostics:
            station=self.scene.anchor(result.diagnostics["docking_anchor_id"])
            pe,re=pose_error(station.mate(self.free_end),result.target)
            se,sr=pose_error(np.asarray(result.diagnostics["planned_support_world"]),self.anchor)
            if pe>1e-6 or re>1e-6 or se>1e-6 or sr>1e-6:raise Refused("规划后的锚点位置或朝向已经变化，请重新规划")
        if result.diagnostics.get("docking_target_kind")=="prop":
            pe,re=pose_error(self.scene.prop_grasp_pose(self.free_end),result.target)
            se,sr=pose_error(np.asarray(result.diagnostics["planned_support_world"]),self.anchor)
            bp,br=pose_error(self.physics.prop_pose(),np.asarray(self.scene.prop["board_pose"]))
            if pe>1e-6 or re>1e-6 or se>1e-6 or sr>1e-6 or bp>1e-6 or br>1e-6:
                raise Refused("规划后的展示牌接口或支撑位置已经变化，请重新规划")
        if np.max(np.abs(result.trajectory.points[0]-self.backend.q)) > np.deg2rad(.75):
            raise Refused("当前姿态与规划起点不一致，请重新规划")

    GUARD={"stop_force_n":None,"abort_force_n":40.,"comply_n_s_per_m":None,"comply_limit_m":.004,"deadband_n":.3}
    JOG_GUARD={"abort_force_n":40.,"comply_n_s_per_m":600.,"comply_rot_nm_s_per_rad":8.,"comply_limit_m":.004,"comply_limit_rad":.04,"deadband_n":.3,"deadband_nm":.02}

    def _start_execution(self, result, guard=None):
        if guard is not None:
            unknown=set(guard)-set(self.GUARD)
            if unknown:raise Refused("力引导运动没有这些设置："+"、".join(sorted(unknown)))
            if result.method!="直线进退":raise Refused("力引导只用于直线进退")
            if self.backend.tool_force(self.free_end) is None:raise Refused("活动端未安装可感知接触力的作业部")
            guard={**self.GUARD,**guard}
        self.target=result.target.copy()
        self.physics.set_target(self.target)
        self.phase="MOVING"
        self.execution=Execution(result,self.backend.time,guard=guard)
        if guard is not None:
            start=self.free_pose()[:3,3];line=result.target[:3,3]-start
            self.execution.origin=start;self.execution.direction=line/max(float(np.linalg.norm(line)),1e-9)
        self._host_at_start=self.backend.host_pose()[:3,:3].copy()
        self.last_execution=None
        self.motion.begin(result.diagnostics.get("motion"))
        self.message="正在执行仿真轨迹"
        self.event("execution_started",support=self.support,target_world=self.target.tolist(),orientation=result.orientation,method=result.method,duration_s=result.trajectory.duration)

    def stop(self,reason="用户停止"):
        if self.backend.passive or (self.phase=="HELD" and self._hold_reason==reason):
            return
        self._hold_reason=reason;self._retreat=None;self._trail.clear()
        self.backend.hold()
        self._jog_guard=None;self._jog_offset[:]=0;self._jog_lock=None
        self.execution=None
        self.transfer=None;self.transfer_stage=None;self.grip=None;self.surveying=None
        self._jog_goal=None
        self._jog_velocity[:]=0;self._jog_guard=None;self._jog_offset[:]=0
        self.phase="HELD"
        self.message=reason+"；保持现有锚点与关节目标"
        self.revision+=1
        self.event("hold",reason=reason,attached=self.attached)

    def resume(self):
        self._commandable()
        if self.phase != "HELD":
            raise Refused("当前不在保持状态")
        locks=self.backend.clamps
        if locks[self.support]["state"]!="clamped":
            raise Refused("支撑端未锁紧，须复位场景后继续")
        if locks[self.free_end]["state"]!="released":
            # A handover stopped half way leaves the other lock part closed. Open it; nothing moves until it is.
            self.backend.detach(self.free_end)
            raise Refused("活动端的锁紧机构正在松开，松开到位后再恢复")
        if sum(self.attached.values())!=1:
            raise Refused("双端保持状态须复位场景后继续")
        checker=CollisionChecker(self.config,self.support,self.anchor,self.scene)
        if not checker.valid(self.backend.q):
            raise Refused("当前姿态未通过碰撞与限位检查")
        p,r=pose_error(self.backend.tcp(self.support),self.anchor)
        if p>.004 or r>np.deg2rad(3):
            raise Refused("支撑端偏差过大，请复位场景")
        self.phase="IDLE";self.standing_off=0.
        self.message="已解除保持，重新规划后可继续"
        self.event("resumed")

    def request_transfer(self,anchor_id=None):
        self.require_idle();self.assist_anchor=None
        end=self.free_end
        if self.prop_held==end:
            raise Refused("活动端握持展示牌期间不可对接锚点，请先放回展示牌")
        occupied=[self.anchor_ids[e] for e,active in self.attached.items() if active]
        station=self.scene.anchor(anchor_id) if anchor_id else self.scene.nearest(self.backend.tcp(end),end,exclude=occupied)
        if station is None or station.id in occupied:
            raise Refused("无可对接的空闲锚点")
        if not station.surveyed:
            raise Refused(f"锚点 {station.name} 的位姿仅来自图纸，尚未标定；请手动对接后按实测登记")
        mating=station.mate(end)
        p,r=pose_error(self.backend.tcp(end),mating)
        if p>self.config["attachment_position_tolerance_m"] or r>np.deg2rad(self.config["attachment_orientation_tolerance_deg"]):
            raise Refused(f"活动端未对准锚点 {station.name}：位置 {p*1000:.2f} mm，姿态 {np.rad2deg(r):.2f}°")
        if np.max(np.abs(self.backend.qvel))>np.deg2rad(2):
            raise Refused("关节尚未停稳")
        self.backend.hold()
        self._jog_guard=None;self._jog_offset[:]=0;self._jog_lock=None
        # The fixture is the requested target, not the measured end pose. Never
        # teleport either the robot or the fixture onto a distant grasp.
        self.anchors[end]=mating.copy()
        self.anchor_ids[end]=station.id
        self.backend.attach(end,mating)
        self.transfer=end;self.transfer_stage="clamping"
        self.transfer_started=self.backend.time
        self.transfer_stable_since=None
        self.phase="TRANSFER"
        self.message=f"已对接 {station.name}：夹紧 {end} 端，承载确认后松开原支撑端"
        self.event("attachment_requested",end=end,anchor_id=station.id,position_error_m=p,orientation_error_rad=r,verification="registered_anchor_geometric_constraint")

    def request_survey(self,anchor_id=None):
        """Clamp the free end where a person has seated it, on an anchor known only from a drawing.

        The drawing is not trusted for where the anchor is, only for which
        one it is: the end must stand within the survey range of where the
        anchor is drawn. The lock then closes on whatever is under it. If it
        bears, the support is handed over as in any handover, and where the
        end is held, reckoned from the joint angles, becomes the anchor's pose.
        """
        self.require_idle();self.assist_anchor=None
        end=self.free_end
        if self.prop_held==end:
            raise Refused("活动端握持展示牌期间不可对接锚点，请先放回展示牌")
        occupied=[self.anchor_ids[e] for e,active in self.attached.items() if active]
        here=self.backend.tcp(end)
        open_=[a for a in self.scene.anchors if not a.surveyed and a.id not in occupied]
        station=self.scene.anchor(anchor_id) if anchor_id else min(open_,key=lambda a:np.linalg.norm(a.mate(end)[:3,3]-here[:3,3]),default=None)
        if station is None or station.id in occupied:
            raise Refused("无待标定的空闲锚点")
        if station.surveyed:
            raise Refused(f"锚点 {station.name} 已标定，请按常规方式对接")
        limits=self.config.raw.get("calibration") or {}
        p,r=pose_error(here,station.mate(end))
        if p>limits.get("survey_radius_m",0.) or r>np.deg2rad(limits.get("survey_angle_deg",0.)):
            raise Refused(f"活动端离图纸上的 {station.name} 太远：位置 {p*1000:.1f} mm，姿态 {np.rad2deg(r):.1f}°，超出标定范围")
        if np.max(np.abs(self.backend.qvel))>np.deg2rad(2):
            raise Refused("关节尚未停稳")
        self.backend.hold()
        self._jog_guard=None;self._jog_offset[:]=0;self._jog_lock=None
        # Here the fixture is where the end stands: that is what is being found out.
        self.anchors[end]=here.copy()
        self.anchor_ids[end]=station.id
        self.backend.attach(end,here)
        self.transfer=end;self.transfer_stage="clamping";self.surveying=station.id
        self.transfer_started=self.backend.time
        self.transfer_stable_since=None
        self.phase="TRANSFER"
        self.message=f"标定 {station.name}：夹紧 {end} 端，承载确认后按实测登记并松开原支撑端"
        self.event("survey_requested",end=end,anchor_id=station.id,off_drawing_m=p,off_drawing_rad=r)

    def anchor_seen(self,anchor_id,pose,source="camera"):
        """Be told where an anchor known only from a drawing has been seen to stand.

        What is seen is used for one thing: the docking assist draws a hand-driven end to where the anchor was seen, since it cannot go by the drawing.
        Nothing is planned on it, and it does not make the anchor surveyed: only a lock that bears does that.
        """
        station=self.scene.anchor(anchor_id);pose=validate_pose(pose)
        if station.surveyed:raise Refused(f"锚点 {station.name} 已经标定")
        limits=self.config.raw.get("calibration") or {};p,r=pose_error(pose,station.pose)
        if p>limits.get("survey_radius_m",0.) or r>np.deg2rad(limits.get("survey_angle_deg",0.)):
            raise Refused(f"看到的 {station.name} 离图纸上的位置太远：{p*1000:.1f} mm，{np.rad2deg(r):.1f}°，超出标定范围")
        before=self.sightings.get(anchor_id);self.sightings[anchor_id]=pose.copy()
        # Seen again where it was seen before is not news.
        if before is None or pose_error(pose,before)[0]>1e-3:self.event("anchor_sighted",anchor_id=anchor_id,source=source,pose=pose.tolist(),off_drawing_m=p,off_drawing_rad=r)

    #: Maximum online thermal / visual pose refinement accepted on an already-surveyed anchor or socket.
    REFINE_RADIUS_M=.008
    REFINE_ANGLE_DEG=4.

    def refine_target(self,kind,target_id,pose,source="camera"):
        """Update the live pose of a surveyed anchor or socket within the thermal/visual refinement envelope."""
        self._commandable()
        pose=validate_pose(pose)
        if kind=="anchor":
            station=self.scene.anchor(target_id)
            if not station.surveyed:raise Refused(f"锚点 {station.name} 尚未标定，请使用标定流程而非在线精修")
            if self.anchor_ids.get(self.support)==target_id:raise Refused("不能在线修改当前支撑锚点位姿")
            nominal=station.pose
        elif kind=="socket":
            outlet=self.outlet(target_id)
            from .objects import true_pose
            actual_socket=true_pose(outlet)
            nominal=np.asarray(outlet["pose"],dtype=float)
        else:
            raise Refused("在线位姿精修仅支持 anchor 或 socket")
        limits=self.config.raw.get("refinement") or {}
        max_p=float(limits.get("radius_m",self.REFINE_RADIUS_M));max_r=float(np.deg2rad(limits.get("angle_deg",self.REFINE_ANGLE_DEG)))
        p,r=pose_error(pose,nominal)
        if p>max_p or r>max_r:
            raise Refused(f"在线精修偏差 {p*1000:.1f} mm / {np.rad2deg(r):.1f}° 超出允许包络（{max_p*1000:.1f} mm / {np.rad2deg(max_r):.1f}°）")
        if kind=="anchor":
            station.pose=pose.copy();self.physics.sync_anchors([self.anchor_ids[e] for e,a in self.attached.items() if a])
        else:
            outlet["pose"]=pose.tolist()
            outlet["misplaced_m"]=(np.linalg.inv(pose) @ actual_socket)[:2,3].tolist()
        self.refinements[kind,target_id]=pose.copy();self._live_checker=None;self.revision+=1
        self.event("target_refined",target_kind=kind,target_id=target_id,source=source,offset_m=p,offset_rad=r)
        return pose.copy()

    def perceive_target(self,kind,target_id,*,apply=True,source="structured_light"):
        """Estimate the 6D pose of an anchor or socket from the free end's RGB-D camera and optionally apply ``refine_target``."""
        from . import perception
        rgbd=self.rgbd()
        if rgbd is None or rgbd[2] is None:
            raise Refused("未提供带深度的末端相机画面，无法解算目标三维位姿")
        rgb,cal,depth_m=rgbd
        cam_scene=camera_pose(self.config,self.free_end,self.backend.tcp(self.free_end))
        if kind=="anchor":
            station=self.scene.anchor(target_id)
            estimated=perception.estimate_anchor_pose(rgb,depth_m,cal["intrinsics"],cam_scene,station.pose,self.config)
        elif kind=="socket":
            outlet=self.outlet(target_id)
            estimated=perception.estimate_socket_pose(rgb,depth_m,cal["intrinsics"],cam_scene,outlet["pose"])
        else:
            raise Refused("结构光感知仅支持 anchor 或 socket")
        if apply:
            self.refine_target(kind,target_id,estimated["pose"],source=source)
            self.message=f"结构光精修 {target_id}：实测偏移 {estimated['shift_m']*1000:.2f} mm（有效点云 {estimated['inliers']} 点）"
        return {**estimated,"pose":estimated["pose"].tolist(),"applied":bool(apply)}

    #: How often what is learned about the space round the robot is noted, s.
    SPACE_PERIOD_S=.25

    def watch_shadow(self,shadow):
        """Start watching the arm against a model of the arm as it should be (``wormlab.shadow``), and stop and hold when they part company; with None, stop watching.

        Where it is the torque of the joints or the lag of the end that parts from the model, the arm has run into something: it is first
        taken back to where it was commanded a moment before, by the way it came and under the same checks, and held there.
        """
        self.shadow=shadow;self._trail.clear();self._retreat=None

    def _parted(self,reason):
        """The shadow says the arm and the model have parted. Take the arm back from what it ran into, if that is what it says, then hold; hold at once otherwise, or when it says so again on the way back."""
        from .shadow import PUSHED,RETREAT_MOST_S
        shadow=self.shadow
        self.event("shadow_tripped",by=shadow.tripped,residual_nm=None if shadow.residual is None else [round(float(value),2) for value in shadow.residual],
                   residuals={name:round(float(value),6) for name,value in shadow.residuals.items() if value is not None},
                   measured=None if shadow.measured is None else {**shadow.measured,"delta":[round(value,6) for value in shadow.measured["delta"]]})
        back=self._trail[0][1] if self._trail else None
        if self._retreat is not None or shadow.tripped not in PUSHED or back is None or sum(self.attached.values())!=1:
            return self.stop(reason)
        # What was under way is given up, and the joints are led back to where they were commanded a moment ago.
        self.backend.hold()
        self.execution=None;self._jog_goal=None;self._jog_velocity[:]=0;self._jog_guard=None;self._jog_offset[:]=0;self._jog_lock=None;self.phase="IDLE"
        began=self.backend.tcp(self.free_end)[:3,3].copy()
        try:leading=self.jog_joints(back)
        except Refused:leading=False
        if not leading:return self.stop(reason)
        self._retreat=(reason,self.backend.time+RETREAT_MOST_S,began);self._trail.clear()
        self.message=reason+"；正在沿来路退回";self.revision+=1

    def watch_space(self,grid):
        """Start keeping what is learned about the space round the robot as it moves, in a grid; with None, stop.

        Where the body has been was empty, and so was what the range sensor in the free end looked through. Nothing is planned
        or refused on it here: it is for the scene a calibration writes.
        """
        self.space=grid;self._space_time=-np.inf;self._space_noted=None

    def _note_space(self):
        chain=self.physics.kin.world(self.backend.q,self.support,self.anchor).points
        # Standing still teaches nothing new: looking again from the same place is not looking twice.
        if self._space_noted is not None and self._space_noted[0]==self.support and np.abs(chain-self._space_noted[1]).max()<self.space.cell/4:return
        self._space_noted=(self.support,chain)
        space.note(self.space,self.config,self.scene,chain,self.backend.ranges(self.free_end),self.sightings)

    def _stands(self,station):
        """Where an anchor is taken to stand for bringing a hand-driven end onto it: where it is, if surveyed; where it was last seen, if only drawn; None if neither."""
        return station.pose if station.surveyed else self.sightings.get(station.id)

    def _measure(self,new):
        """What a handover measures: where the anchor the new end is locked to stands, seen from the anchor the old support is on, by the joint angles alone."""
        old=self.support;seat=self.backend.tcp(new)
        frame=lambda end,mate:mate if end=="A" else mate @ inverse(FLIP_B)
        relative=inverse(frame(old,self.anchors[old])) @ frame(new,seat)
        self.event("anchor_measured",from_anchor=self.anchor_ids[old],anchor_id=self.anchor_ids[new],relative_pose=relative.tolist(),survey=self.surveying is not None,q_rad=self.backend.q.tolist())
        if self.surveying is None:
            # An anchor found well off where the scene has it: the scene wants surveying again. The handover goes on; this is said, not acted on.
            station=self.scene.anchor(self.anchor_ids[new]);limits=self.config.raw.get("calibration") or {};moved,turned=pose_error(frame(new,seat),station.pose)
            if moved>limits.get("resurvey_position_m",np.inf) or turned>np.deg2rad(limits.get("resurvey_angle_deg",np.inf)):
                self.anchors_off[station.id]={"position_m":moved,"angle_rad":turned}
                self.event("anchor_off_scene",anchor_id=station.id,from_anchor=self.anchor_ids[old],position_m=moved,angle_rad=turned)
        return seat,frame(new,seat)

    def select_anchor(self,anchor_id):
        if self.phase not in ("IDLE","HELD"):
            raise Refused("运动时不能切换对接目标")
        station=self.scene.anchor(anchor_id)
        self.selected_anchor_id=station.id
        self.set_target(station.mate(self.free_end))
        return self.target.copy()

    def docking_status(self,anchor_id=None):
        station=self.scene.anchor(anchor_id or self.selected_anchor_id)
        p,r=pose_error(self.backend.tcp(self.free_end),station.mate(self.free_end))
        occupied=any(active and self.anchor_ids[e]==station.id for e,active in self.attached.items())
        holding_prop=self.prop_held==self.free_end
        ready=self.phase=="IDLE" and not occupied and not holding_prop and p<=self.config["attachment_position_tolerance_m"] and r<=np.deg2rad(self.config["attachment_orientation_tolerance_deg"]) and np.max(np.abs(self.backend.qvel))<=np.deg2rad(2)
        return {"ready":bool(ready),"occupied":bool(occupied),"holding_prop":bool(holding_prop),"anchor_id":station.id,"position_error_m":p,"orientation_error_rad":r}

    def edit_anchor(self,anchor_id,pose):
        self._commandable()
        if self.phase not in ("IDLE","HELD"):
            raise Refused("请停止运动后编辑场景锚点")
        pose=validate_pose(pose)
        station=self.scene.anchor(anchor_id)
        active_end=next((e for e,active in self.attached.items() if active and self.anchor_ids[e]==anchor_id),None)
        if active_end is not None and sum(self.attached.values())!=1:
            raise Refused("双端固定时不可编辑已占用锚点")
        station.pose=pose.copy()
        if active_end is not None:
            mating=station.mate(active_end)
            self.anchors[active_end]=mating.copy()
            try:self.backend.relocate(self.backend.q,active_end,mating)
            except NotImplementedError as unsupported:raise Refused(str(unsupported)) from None
            self.motion.rebase()
            self.message="编辑支撑锚点：仿真姿态已随场景复位，不属于机器人运动"
        self.physics.sync_anchors([self.anchor_ids[e] for e,a in self.attached.items() if a])
        self.revision+=1;self._live_checker=None
        self.event("anchor_edited",anchor_id=anchor_id,pose=pose.tolist(),reset_pose=active_end is not None)

    def add_anchor(self,pose,name=None):
        self._commandable()
        if self.phase not in ("IDLE","HELD"):
            raise Refused("请停止运动后添加锚点")
        if len(self.scene.anchors)>=MAX_ANCHORS:
            raise Refused(f"最多支持 {MAX_ANCHORS} 个锚点")
        i=1
        ids={a.id for a in self.scene.anchors}
        while f"custom_{i}" in ids:i+=1
        station=Anchor(f"custom_{i}",name or f"新增锚点 {i}",validate_pose(pose).copy(),"custom")
        self.scene.anchors.append(station);self.physics.sync_anchors([self.anchor_ids[e] for e,a in self.attached.items() if a])
        self.revision+=1;self._live_checker=None
        return station

    def remove_anchor(self,anchor_id):
        self._commandable()
        self.scene.anchor(anchor_id)
        if self.phase not in ("IDLE","HELD") or any(a and self.anchor_ids[e]==anchor_id for e,a in self.attached.items()):
            raise Refused("不能删除运动中或已被机器人占用的锚点")
        self.scene.anchors=[a for a in self.scene.anchors if a.id!=anchor_id]
        self.scene.route=[a for a in self.scene.route if a!=anchor_id]
        if self.scene.prop:
            self.scene.prop["return_route"]=[a for a in self.scene.prop.get("return_route",[]) if a!=anchor_id]
        if self.scene.start_anchor==anchor_id:self.scene.start_anchor=self.anchor_ids[self.support]
        self.selected_anchor_id=self.scene.anchors[0].id
        self.physics.sync_anchors([self.anchor_ids[e] for e,a in self.attached.items() if a])
        self.revision+=1;self._live_checker=None

    # How far a hand-driven target may run ahead of the end it is leading.
    FOLLOW_LEAD_M=.03
    DOCKING_LEAD_M=.008
    FOLLOW_LEAD_RAD=np.deg2rad(6)

    def within_reach(self,target):
        """A hand-driven target, pulled back to where the end can keep up with it.

        The target leads the end by at most a short distance and a small
        angle, so it moves no faster than the arm does and the two stay together.

        In the channel into an anchor there is one way to go: along the
        anchor's axis, facing along it. What the hand asks for there is taken
        as how far along the axis and how far turned about it, and nothing
        else, so the target is on the axis whatever was asked and an end that
        has strayed from it is led back.
        """
        tcp=self.backend.tcp(self.free_end);pose=validate_pose(target).copy()
        line=self._docking_line()
        if line is None:
            offset=pose[:3,3]-tcp[:3,3];distance=float(np.linalg.norm(offset))
            if distance>self.FOLLOW_LEAD_M:pose[:3,3]=tcp[:3,3]+offset*self.FOLLOW_LEAD_M/distance
            # A target that comes to a channel before the end does waits at its mouth for the end, so that it is not pulled back when the end arrives.
            for station in self.scene.anchors:
                seat=station.mate(self.free_end)[:3,3];axis=station.pose[:3,2];ahead=pose[:3,3]-seat;along=float(ahead @ axis)
                if station.surveyed and -CollisionChecker.ON_AXIS_M<=along<CollisionChecker.AXIS_REACH_M and float(np.linalg.norm(ahead-along*axis))<=2*CollisionChecker.ON_AXIS_M:
                    pose[:3,3]+=max(min(float((tcp[:3,3]-seat) @ axis)-self.DOCKING_LEAD_M,CollisionChecker.AXIS_REACH_M)-along,0.)*axis
        else:
            # The joints, each at its own pace, carry the end off the straight way to a target far ahead, and here it may stand only a hair off the axis: the target leads by less.
            station,seat,axis=line;facing=station.mate(self.free_end)[:3,2];reached=float((tcp[:3,3]-seat) @ axis)
            pose[:3,3]=seat+float(np.clip((pose[:3,3]-seat) @ axis,max(0.,reached-self.DOCKING_LEAD_M),reached+self.DOCKING_LEAD_M))*axis
            lean=np.cross(pose[:3,2],facing);sine=float(np.linalg.norm(lean))
            if sine>1e-12:pose[:3,:3]=Rotation.from_rotvec(lean/sine*float(np.arctan2(sine,pose[:3,2] @ facing))).as_matrix() @ pose[:3,:3]
            # Set down on the seat, it takes the mating pose itself if it is turned no further from it than a handover accepts: the lock would otherwise wrench it there.
            mating=station.mate(self.free_end)
            if float((pose[:3,3]-seat) @ axis)<=1e-6 and pose_error(pose,mating)[1]<=np.deg2rad(self.config["attachment_orientation_tolerance_deg"]):pose=mating.copy()
        turn=rotation_vector(pose[:3,:3] @ tcp[:3,:3].T);angle=float(np.linalg.norm(turn))
        if angle>self.FOLLOW_LEAD_RAD:pose[:3,:3]=Rotation.from_rotvec(turn*self.FOLLOW_LEAD_RAD/angle).as_matrix() @ tcp[:3,:3]
        return pose

    def seek(self,kind=None,target_id=None):
        """Have the free end's camera look for the tag of an anchor or a socket, or for none. What it reads goes into every snapshot from then on."""
        if kind is None:self.sought=None;return
        if kind not in ("anchor","socket"):raise Refused("只能寻找锚点或插座的二维码")
        if kind=="socket":self.outlet(target_id)
        elif all(station.id!=target_id for station in self.scene.anchors):raise Refused("锚点不存在："+str(target_id))
        self.sought=(kind,target_id)

    def fiducial(self,clear=False):
        """What the free end's camera reads off the tag it is looking for (``wormlab.fiducial``). None when it looks for none, or the backend has no tag detector. ``clear`` asks a simulation what would be read with no glare, loss or noise."""
        return None if self.sought is None else self.backend.fiducial(self.free_end,*self.sought,clear=clear)

    def picture(self,end=None):
        """What the camera of an end sees now, the free end's unless told otherwise: the picture and how it was taken. None when no camera has been given."""
        if self.camera is None:return None
        seen=self.camera(end or self.free_end)
        return None if seen is None else seen[:2]

    def rgbd(self,end=None):
        """The end camera's RGB picture, calibration and metric depth map (m, or None if the camera has no depth)."""
        if self.camera is None:return None
        seen=self.camera(end or self.free_end)
        return None if seen is None else (seen[0],seen[1],(seen[2] if len(seen)>2 else None))

    def set_takeover(self,on,source="panel"):
        """A person takes over from a policy, or gives the robot back. The samples in between are marked as taken over."""
        if bool(on)!=self.takeover:
            self.takeover=bool(on);self.takeover_source=source if on else None;self.event("takeover_started" if on else "takeover_ended",source=source)

    def stand_off(self,level,source):
        """What whoever drives makes of going on, said as often as it likes: it would carry on (0), hold where it is (.5), or back straight out of the mouth and hold (1). Every sample from here on says so, until it says otherwise or the hold is left."""
        if isinstance(level,bool) or level not in (0.,.5,1.):raise Refused("驻留请求须为 0（继续）、0.5（原地驻留）或 1（退出后驻留）")
        if float(level)!=self.standing_off:
            self.standing_off=float(level);self.event("stand_off_asked",level=float(level),source=source)

    def set_assist(self,on):
        """Turn the docking assist on or off."""
        self.assist_on=bool(on);self.assist_anchor=None
        self.event("assist_changed",on=self.assist_on)

    def _assisted(self,target):
        """A hand-driven target, reshaped for docking if the assist is on and the end is in the space above a free anchor."""
        self.assist_anchor=None
        if not self.assist_on or self.prop_held==self.free_end:return target
        end=self.free_end;limits=assist.settings(self.config);best=None
        occupied={self.anchor_ids[e] for e,active in self.attached.items() if active}
        for station in self.scene.anchors:
            # The assist draws the end to where an anchor is known to be: surveyed, or at least seen. One that is only drawn it leaves alone.
            stands=self._stands(station)
            if station.id in occupied or station.id in self.bad_anchors or stands is None:continue
            mate=stands if end=="A" else stands @ FLIP_B
            inside,height,across=assist.captured(limits,target,mate,stands[:3,2])
            if inside and (best is None or across<best[0]):best=(across,station,mate,stands[:3,2])
        if best is None:return target
        self.assist_anchor=best[1].id
        return assist.shape(limits,target,self.target,best[2],best[3],self.backend.tcp(end),self.roll_room(end))

    def alignment(self):
        """How the free end stands to the anchor the assist has its target on: how far along the docking line, how far off it, and how far turned from the mating attitude. None when the assist has it on none."""
        if self.assist_anchor is None or self.phase not in ("IDLE","JOGGING"):return None
        end=self.free_end;station=self.scene.anchor(self.assist_anchor);stands=self._stands(station)
        if stands is None:return None
        mate=stands if end=="A" else stands @ FLIP_B;axis=stands[:3,2];tcp=self.backend.tcp(end)
        offset=tcp[:3,3]-mate[:3,3];height=float(offset @ axis);limits=assist.settings(self.config)
        across=float(np.linalg.norm(offset-height*axis));angle=float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(mate[:3,:3] @ tcp[:3,:3].T).as_rotvec())))
        return {"anchor":station.id,"height_m":height,"across_m":across,"angle_deg":angle,"seat":mate[:3,3].tolist(),
                "on_line":across<=limits["gate_across_m"] and angle<=limits["gate_angle_deg"]}

    def roll_room(self,end):
        """What is left of an end's roll joint: the axis in the scene it turns the free end about, and how far it can still turn against and along it, rad."""
        joint=tooling.roll_joint(end);q=self.backend.desired;kin=self.physics.kin;nudged=q.copy();nudged[joint]+=1e-3
        turn=Rotation.from_matrix(kin.free_pose(nudged,self.support,self.anchor)[:3,:3] @ kin.free_pose(q,self.support,self.anchor)[:3,:3].T).as_rotvec()
        least,most=self.config.limits[joint]-q[joint]
        return turn/np.linalg.norm(turn),float(least),float(most)

    def jog_to(self,target,orientation=True,within_s=None,guard=None,lock=None):
        """Lead the free end towards a pose. It comes to rest there, unless ``within_s`` says when it is to be there with more to follow: then it goes at the even pace that gets it there by then."""
        self._commandable()
        if self.phase not in ("IDLE","JOGGING") or sum(self.attached.values())!=1:
            raise Refused("当前阶段不能实时调整末端")
        self._free_lock_open()
        if guard is not None:
            unknown=set(guard)-set(self.JOG_GUARD)
            if unknown:raise Refused("实时柔顺没有这些设置："+"、".join(sorted(unknown)))
            if self.backend.end_wrench(self.free_end) is None:raise Refused("后端未提供末端六维接触力反馈")
            resolved_guard={**self.JOG_GUARD,**guard}
        else:
            resolved_guard=None
        lock_spec=None if lock is None else (int(lock),float(self.backend.desired[int(lock)]))
        target=self._assisted(validate_pose(target))
        # Where the arm is already heading: the target falls back to this if the new one cannot be reached.
        heading=self.physics.kin.free_pose(self._jog_goal if self.phase=="JOGGING" and self._jog_goal is not None else self.backend.desired,self.support,self.anchor)
        self.target=validate_pose(target).copy();self.physics.set_target(self.target)
        if self._live_checker is None:
            self._live_checker=CollisionChecker(self.config,self.support,self.anchor,self.scene,payload=self._prop_offset)
        aim=apply_local_delta(self.target,self._jog_offset,self.free_end) if resolved_guard is not None and np.any(self._jog_offset) else self.target
        reach=lambda pose:self.physics.kin.solve(pose,self.backend.desired,self.support,self.anchor,orientation=orientation,valid=self._live_checker.valid,max_attempts=1,max_evaluations=45,local=True,lock=lock_spec)
        result=reach(aim);line=self._docking_line()
        if (not result.success or not self._live_checker.edge(self.backend.desired,result.q)) and aim is not self.target:
            result=reach(self.target)
        if (not result.success or not self._live_checker.edge(self.backend.desired,result.q)) and line is not None and within_s is not None and lock_spec is None:
            # Fallback rail inside the 4 mm docking corridor: absorb small (< 8 mm) policy lateral/tilt jitter onto the corridor axis while still rejecting gross off-axis pushes.
            station,seat,axis=line;ahead=self.target[:3,3]-seat;along=float(ahead @ axis)
            if float(np.linalg.norm(ahead-along*axis))<=.008:
                railed=self.target.copy()
                railed[:3,3]=seat+float(np.clip(along,0.,CollisionChecker.AXIS_REACH_M))*axis
                facing=station.mate(self.free_end)[:3,2];lean=np.cross(railed[:3,2],facing);sine=float(np.linalg.norm(lean))
                if sine>1e-12:railed[:3,:3]=Rotation.from_rotvec(lean/sine*float(np.arctan2(sine,railed[:3,2] @ facing))).as_matrix() @ railed[:3,:3]
                mating=station.mate(self.free_end)
                if along<=1e-4 and pose_error(railed,mating)[1]<=np.deg2rad(self.config["attachment_orientation_tolerance_deg"]):railed=mating.copy()
                cand=reach(railed)
                if cand.success and self._live_checker.edge(self.backend.desired,cand.q):
                    self.target=railed;self.physics.set_target(self.target);result=cand
        if (not result.success or not self._live_checker.edge(self.backend.desired,result.q)) and aim is not self.target:
            result=reach(self.target)
        if not result.success or not self._live_checker.edge(self.backend.desired,result.q):
            self.target=heading;self.physics.set_target(self.target);tcp=self.backend.tcp(self.free_end)
            over=next((station for station in self.scene.anchors if 0<=float((tcp[:3,3]-station.mate(self.free_end)[:3,3]) @ station.pose[:3,2])<=CollisionChecker.AXIS_REACH_M
                       and float(np.linalg.norm(np.cross(tcp[:3,3]-station.mate(self.free_end)[:3,3],station.pose[:3,2])))<=.06),None)
            self.message=(f"活动端位于 {line[0].name} 的对接通道内，仅可沿锚点轴线进出；沿轴线退出约 {CollisionChecker.AXIS_REACH_M*1000:.0f} mm 后可自由移动" if line is not None
                          else f"活动端未对准 {over.name} 的轴线（容许偏差 {CollisionChecker.ON_AXIS_M*1000:.0f} mm），无法继续下行。请先移至其正上方约 {CollisionChecker.AXIS_REACH_M*1000:.0f} mm 处再下行，或启用“对接辅助”，或使用“前往所选锚点并对接”" if over is not None
                          else "目标位姿不可达或途中存在碰撞，目标保持在上一个可达位姿。请调整方向，或使用“规划路径”绕行")
            return False
        led="实时跟随末端目标；移动和旋转均受关节速度、加速度与碰撞约束" if line is None else f"活动端位于 {line[0].name} 的对接通道内，沿锚点轴线进出；退出约 {CollisionChecker.AXIS_REACH_M*1000:.0f} mm 后可自由移动"
        # The arm keeps a good posture as it is led: one short step along its spare freedom, by the same cost plans are chosen by.
        # Not on the line into an anchor or when locked/complying in a funnel: there the end has to stay on its axis.
        if lock_spec is None and resolved_guard is None and min(np.linalg.norm(station.mate(self.free_end)[:3,3]-self.target[:3,3]) for station in self.scene.anchors)>CollisionChecker.AXIS_REACH_M:
            eased=Posture(self.physics.kin,self.support,self.anchor,self.backend.desired,[outward(self.anchor,self.support)],weights=self.posture_weights,gravity=self.gravity()).ease(self.target,result.q,orientation)
            if eased is not result.q and self._live_checker.valid(eased) and self._live_checker.edge(self.backend.desired,eased):result.q=eased
        if self.phase!="JOGGING":self.motion.begin()
        self._jog_guard=resolved_guard;self._jog_lock=lock_spec
        if resolved_guard is None:self._jog_offset[:]=0
        self._jog_goal=result.q.copy();self.phase="JOGGING";self._jog_due=None if within_s is None else self.backend.time+float(within_s)
        self.message=led
        return True

    def _docking_line(self):
        """The anchor in which the free end is seated or on whose docking line it stands: the anchor, the seat and the axis. None when it stands on none."""
        end=self.free_end;tcp=self.backend.tcp(end)[:3,3]
        for station in self.scene.anchors:
            # An anchor that is only drawn has no line: where it really stands is for the hand to find, within what the checks allow of one not yet surveyed.
            if not station.surveyed:continue
            seat=station.mate(end)[:3,3];axis=station.pose[:3,2];offset=tcp-seat;along=float(offset @ axis)
            if -CollisionChecker.ON_AXIS_M<=along<=CollisionChecker.AXIS_REACH_M and float(np.linalg.norm(offset-along*axis))<=2*CollisionChecker.ON_AXIS_M:return station,seat,axis
        return None

    def jog_twist(self,linear,angular=(0.,0.,0.),duration_s=.1,orientation=True):
        """Lead the free end at a velocity for a short while: the target moves on from where it stands."""
        linear=np.asarray(linear,dtype=float);angular=np.asarray(angular,dtype=float)
        if linear.shape!=(3,) or angular.shape!=(3,) or not np.isfinite(linear).all() or not np.isfinite(angular).all() or not 0<duration_s<=1:
            raise Refused("速度旋量须为有限的三维线速度和角速度，持续时间在 1 s 以内")
        pose=self.target.copy();pose[:3,3]+=linear*duration_s
        pose[:3,:3]=Rotation.from_rotvec(angular*duration_s).as_matrix() @ pose[:3,:3]
        return self.jog_to(self.within_reach(pose),orientation)

    def grasp_prop(self):
        self.require_idle()
        if not self.scene.prop or self.prop_held:
            raise Refused("场景中无可拾取的展示牌")
        grasp=self.scene.prop_grasp_pose(self.free_end)
        p,r=pose_error(self.backend.tcp(self.free_end),grasp)
        if p>.004 or r>np.deg2rad(3):
            raise Refused("活动末端尚未对接展示牌背面中心接口")
        if np.max(np.abs(self.backend.qvel))>np.deg2rad(2):
            raise Refused("关节尚未停稳")
        if not self.last_execution or not self.last_execution.get("prealigned") or self.last_execution.get("docking_target_kind")!="prop":
            raise Refused("请先执行展示牌接口的预对齐与轴向对接")
        self.prop_held=self.free_end
        self._live_checker=None
        # Use the nominal mating transform so the rigid visual attachment does
        # not preserve a small execution error as a permanent mounting gap.
        self._prop_offset=inverse(grasp) @ np.asarray(self.scene.prop["board_pose"])
        self.physics.set_prop_pose(self.backend.tcp(self.free_end) @ self._prop_offset)
        self.event("prop_grasped",end=self.prop_held,model="kinematic_visual_prop",mount="back_center")
        self.message="已握持 Asterdock 展示牌（视觉载荷）"

    def jog_joints(self,goal):
        self._commandable()
        if self.phase not in ("IDLE","JOGGING") or sum(self.attached.values())!=1:
            raise Refused("当前阶段不能手动调整关节")
        self._free_lock_open()
        goal=np.asarray(goal,dtype=float)
        if not self.config.in_limits(goal):raise Refused("关节目标须为七个有限角度，并在关节限位内")
        if self._live_checker is None:
            self._live_checker=CollisionChecker(self.config,self.support,self.anchor,self.scene,payload=self._prop_offset)
        if not self._live_checker.edge(self.backend.desired,goal):
            line=self._docking_line()
            self.message=(f"活动端位于 {line[0].name} 的对接通道内，单关节转动会与锚点干涉。请先以末端操控沿轴线退出约 {CollisionChecker.AXIS_REACH_M*1000:.0f} mm，再调整关节" if line is not None
                          else "该关节目标存在碰撞或安全间隙不足，关节保持在上一个可达角度")
            return False
        if self.phase!="JOGGING":self.motion.begin()
        self._jog_goal=goal.copy();self.phase="JOGGING";self.last_execution=None;self._jog_due=None
        self.target=self.physics.kin.free_pose(goal,self.support,self.anchor);self.physics.set_target(self.target)
        self.message="手动关节操控；运动受速度、加速度、碰撞和限位约束"
        return True

    def prop_motion_target(self,board_pose):
        if not self.prop_held:raise Refused("尚未连接展示牌")
        return validate_pose(board_pose) @ inverse(self._prop_offset)

    def put_down_prop(self):
        self.require_idle()
        if not self.prop_held:raise Refused("当前未握持展示牌")
        p,r=pose_error(self.physics.prop_pose(),np.asarray(self.scene.prop["board_pose"]))
        if p>.004 or r>np.deg2rad(3) or np.max(np.abs(self.backend.qvel))>np.deg2rad(2):
            raise Refused("展示牌尚未回到地面放置位姿并停稳")
        end=self.prop_held;self.prop_held=None;self._prop_offset=None;self._live_checker=None
        self.physics.set_prop_pose(np.asarray(self.scene.prop["board_pose"]))
        self.event("prop_placed",end=end,position_error_m=p,orientation_error_rad=r)
        self.message="展示牌已放回地面并解锁背面接口，可继续行走"

    def release(self,end):
        if end not in ("A","B"):
            raise Refused("未知端点")
        if self.attached[end] and sum(self.attached.values())<=1:
            raise Refused("禁止释放唯一支撑端")
        if self.phase!="TRANSFER" or self.transfer==end:
            raise Refused("锚点释放只能由已验证的交接阶段触发")
        self.backend.detach(end)

    def _monitor(self):
        p=self.backend
        if not p.finite:
            self.stop("仿真状态非有限数"); return
        max_qvel=np.deg2rad(250 if self.phase=="TRANSFER" else 100)
        if np.max(np.abs(p.qvel))>max_qvel:
            self.stop("仿真关节速度异常"); return
        for end,active in self.attached.items():
            if active:
                ep,er=pose_error(p.tcp(end),self.anchors[end])
                if ep>.012 or er>np.deg2rad(7):
                    self.stop(f"{end} 端锚定偏差超限"); return
        fault=p.fault()
        if fault:
            self.stop(fault); return
        if not self.config.in_limits(p.q):
            self.stop("仿真关节超出允许范围")

    def _docking_feedback(self,execution,elapsed):
        diagnostics=execution.plan.diagnostics
        if "approach_start_s" not in diagnostics:return
        target_id=diagnostics.get("docking_target_id",diagnostics.get("docking_anchor_id"))
        label="展示牌接口" if diagnostics.get("docking_target_kind")=="prop" else "锚点"
        for stage in diagnostics["stages"]:
            if stage["start_s"]<=elapsed<=stage["end_s"]:
                name={"withdrawal":"沿旧锚点法线退出","prealignment":f"前往{label}外侧 80mm 预对准位","approach":f"沿对接轴直线接近{label}"}[stage["kind"]]
                if execution.motion_stage!=stage["kind"]:
                    execution.motion_stage=stage["kind"];self.message=name
                    self.event("docking_stage",stage=stage["kind"],anchor_id=stage.get("anchor_id",target_id),target_kind=diagnostics.get("docking_target_kind","anchor"))
                if stage["kind"]=="prealignment":return
                a=np.asarray(stage["line_start_world"]);b=np.asarray(stage["line_end_world"])
                axis=b-a;length=float(np.linalg.norm(axis));axis/=max(length,1e-12)
                actual=self.backend.tcp(self.free_end)
                projection=float(np.dot(actual[:3,3]-a,axis))
                error=float(np.linalg.norm(actual[:3,3]-(a+np.clip(projection,0,length)*axis)))
                execution.max_lateral_error_m=max(execution.max_lateral_error_m,error)
                reference=actual.copy();reference[:3,:3]=stage["rotation_world"]
                _,rotation_error=pose_error(actual,reference)
                if error>.0015 or rotation_error>np.deg2rad(2):self.stop("直线对接通道跟踪偏差超限，已停止并保持支撑")
                return

    def step(self,steps=1):
        p=self.backend;shown=self.physics
        if p.passive:
            # Nothing is decided here: the recorded samples go by and the controller follows them.
            for _ in range(steps):p.advance()
            p.observe();self._adopt(p.frame);return
        for _ in range(steps):
            now=p.time
            if self.phase=="JOGGING" and self._jog_goal is not None:
                dt=self.config["timestep_s"]
                delta=self._jog_goal-p.desired
                # Include one discrete integration step in the stopping-distance
                # budget. Never flip a commanded velocity when the user reverses
                # a drag: first decelerate through zero at the acceleration cap.
                adt=self.config.amax*dt
                previous_velocity=self._jog_velocity.copy()
                braking=(np.sqrt(adt*adt+8*self.config.amax*np.abs(delta))-adt)/2
                # The joints go together. Each has a pace it could go at towards its own goal; all take that of the slowest, so the arm
                # moves along the straight line between the two postures. That line is the one that was checked when the goal was taken up.
                size=np.abs(delta);moving=size>1e-9;left=None if self._jog_due is None else self._jog_due-now
                if not moving.any():pace=0.
                # A goal to be at by a time, with another to follow: at the even pace that gets there then, not slowing to a stop on the way.
                elif left is not None and left>dt/2:pace=min(1/left,float(np.min(self.config.vmax/size[moving])))
                else:pace=float(np.min(np.minimum(self.config.vmax,braking)[moving]/size[moving]))
                # Getting going they keep together too: none is asked to gain speed faster than it can. One that is still going the
                # other way is not waited for, and every joint slows as hard as it may: what stops it short of its goal is never held back.
                towards=self._jog_velocity*np.sign(delta);gaining=moving&(towards>=0)
                if gaining.any():pace=min(pace,float(np.min(((towards+adt)/np.maximum(size,1e-12))[gaining])))
                self._jog_velocity+=np.clip(delta*pace-self._jog_velocity,-adt,adt)
                change=self._jog_velocity*dt
                candidate=p.desired+change
                if self._live_checker is not None and not self._live_checker.valid(candidate):
                    # A hand-led motion that would come too close stops where it is, at the last pose that was clear, and the hand can lead it another way at once.
                    p.desired_velocity=np.zeros(7);self._jog_velocity[:]=0;self._jog_goal=None;self.phase="IDLE";self.target=self.physics.kin.free_pose(p.desired,self.support,self.anchor);self.physics.set_target(self.target)
                    self.message="继续沿该方向运动将发生碰撞或超出关节限位，已原地停止；可改变方向继续操控";self.event("jog_blocked")
                else:
                    p.desired=candidate;p.desired_velocity=self._jog_velocity.copy()
                if self.phase=="JOGGING" and np.max(np.abs(delta))<1e-5 and np.max(np.abs(previous_velocity))<=adt and np.max(np.abs(self._jog_velocity))<=adt and np.max(np.abs(p.qvel))<np.deg2rad(1.5):
                    p.desired_velocity[:]=0
                    self._jog_velocity[:]=0;self.phase="IDLE"
            execution=self.execution
            if execution is not None:
                elapsed=now-execution.start_time
                diagnostics=execution.plan.diagnostics
                if "approach_start_s" in diagnostics and not execution.docking_checked and elapsed>=diagnostics["approach_start_s"]:
                    pe,re=pose_error(p.tcp(self.free_end),np.asarray(diagnostics["hover_world"]))
                    if pe>.0015 or re>np.deg2rad(1) or np.max(np.abs(p.qvel))>np.deg2rad(2):
                        self.stop("80mm 预对准尚未稳定，拒绝开始直线对接")
                    else:
                        execution.docking_checked=True
                        self.event("docking_prealigned",anchor_id=diagnostics.get("docking_target_id",diagnostics.get("docking_anchor_id")),target_kind=diagnostics.get("docking_target_kind","anchor"),standoff_m=diagnostics["standoff_m"],position_error_m=pe,orientation_error_rad=re,tcp_world=p.tcp(self.free_end).tolist())
                if self.execution is not None:
                    p.desired,p.desired_velocity=execution.plan.trajectory.sample(elapsed)
                    if execution.guard is not None:p.desired=p.desired+execution.dq
            p.advance()
            # The joints are driven every integration step. Watching over the
            # motion, measuring it and refreshing what is observed happen once
            # per control period.
            self._steps+=1
            if self._steps%self.CONTROL_STEPS:continue
            p.observe()
            self.motion.advance(p.q,shown.chain_positions(),*shown.arm_momentum(self.anchor))
            if self.prop_held:
                shown.set_prop_pose(p.tcp(self.prop_held) @ self._prop_offset)
            self._monitor()
            now=p.time
            if self.execution is not None:
                execution=self.execution
                elapsed=now-execution.start_time
                self._docking_feedback(execution,elapsed)
                if self.execution is not None and execution.guard is not None:self._feel(execution,elapsed)
                if self.execution is None:continue
                if elapsed>=execution.plan.trajectory.duration:
                    goal=execution.plan.target.copy();goal[:3,3]+=execution.offset
                    pe,re=pose_error(p.tcp(self.free_end),goal)
                    passed=pe<.0025 and (not execution.plan.orientation or re<np.deg2rad(2)) and np.max(np.abs(p.qvel))<np.deg2rad(1.5)
                    if passed:
                        if execution.settled_since is None:
                            execution.settled_since=now
                        if now-execution.settled_since>=.2:
                            self.last_execution={"success":True,"position_error_m":pe,"orientation_error_rad":re,"sim_duration_s":elapsed,**self.motion.report()}
                            if execution.guard is not None:self.last_execution.update(self._felt(execution,False))
                            if "approach_start_s" in execution.plan.diagnostics:
                                self.last_execution.update(docking_target_kind=execution.plan.diagnostics.get("docking_target_kind","anchor"),prealigned=execution.docking_checked,max_lateral_error_m=execution.max_lateral_error_m)
                                if "docking_anchor_id" in execution.plan.diagnostics:self.last_execution["docking_anchor_id"]=execution.plan.diagnostics["docking_anchor_id"]
                            if self.environment["floating_base"]:
                                # How far the host turned in answer to this move, in its frame at the start of it.
                                self.last_execution.update(host_turn_rad=rotation_vector(self._host_at_start.T @ p.host_pose()[:3,:3]).tolist(),planned_host_turn_rad=execution.plan.diagnostics.get("motion",{}).get("host_turn_rad"))
                            self.event("execution_completed",**{key:value for key,value in self.last_execution.items() if key!="force_curve"})
                            self.execution=None
                            self.phase="IDLE"
                            self.message=f"已到达：位置误差 {pe*1000:.2f} mm，姿态误差 {np.rad2deg(re):.2f}°"
                    else:
                        execution.settled_since=None
                    if self.execution is not None and elapsed>execution.plan.trajectory.duration+4:
                        force=p.tool_force(self.free_end) if execution.guard is not None else None
                        against=0. if force is None else -float(force @ execution.direction)
                        if force is not None and float(np.linalg.norm(force))>self.GUARD["deadband_n"]:
                            # A move that feels its way and is held short of its end by what it presses on, head on or sideways, has been stopped by the force, not lost.
                            p.desired=p.q.copy();p.desired_velocity=np.zeros(7)
                            self.last_execution={"success":True,"position_error_m":pe,"orientation_error_rad":re,"sim_duration_s":elapsed,**self.motion.report(),**self._felt(execution,True),"contact_force_n":against}
                            self.event("execution_completed",**{key:value for key,value in self.last_execution.items() if key!="force_curve"})
                            self.execution=None;self.phase="IDLE";self.message=f"受 {against:.1f} N 阻力而停于终点之前：行程 {self.last_execution['travel_m']*1000:.1f} mm"
                        else:
                            self.last_execution={"success":False,"position_error_m":pe,"orientation_error_rad":re}
                            self.stop("轨迹到达超时")
            if self.phase=="JOGGING" and self._jog_guard is not None:self._feel_jog()
            if self.shadow is not None:
                amiss=self.shadow.watch(self)
                if self.phase in ("MOVING","JOGGING") and self._retreat is None:
                    self._trail.append((now,p.desired.copy()))
                    while now-self._trail[0][0]>self.shadow.retreat_s:self._trail.popleft()
                elif self._retreat is None:self._trail.clear()
                if amiss:self._parted(amiss)
                elif self._retreat is not None and (self.phase!="JOGGING" or now>=self._retreat[1]):
                    # Back where it was a moment ago, or as far back as it got: held there.
                    reason,_,began=self._retreat;self._retreat=None
                    self.stop(f"{reason}；已沿来路退回 {float(np.linalg.norm(p.tcp(self.free_end)[:3,3]-began))*1000:.0f} mm")
            if self.phase=="TRANSFER":self._hand_over(now)
            if self.phase=="GRIPPING":self._gripping(now)
            if self.scene.wings:self._watch_wings(now)
        # Whoever asked for these steps reads the state they ended on.
        p.observe()
        if self.space is not None and abs(p.time-self._space_time)>=self.SPACE_PERIOD_S:
            self._space_time=p.time;self._note_space()
        if self.prop_held:shown.set_prop_pose(p.tcp(self.prop_held) @ self._prop_offset)

    def _feel_jog(self):
        """6D admittance compliance and overload guard during continuous jogging in the contact funnel."""
        guard=self._jog_guard;wrench=self.backend.end_wrench(self.free_end)
        if wrench is None:return
        size=float(np.linalg.norm(wrench[:3]))
        if size>guard["abort_force_n"]:
            self.stop(f"接触力 {size:.1f} N 超过上限 {guard['abort_force_n']:.0f} N");return
        dt=self.CONTROL_STEPS*self.config["timestep_s"];changed=False
        across=wrench[:2];push=float(np.linalg.norm(across))
        if guard["comply_n_s_per_m"] and push>guard["deadband_n"]:
            self._jog_offset[:2]+=across*(1.-guard["deadband_n"]/push)/guard["comply_n_s_per_m"]*dt
            reach=float(np.linalg.norm(self._jog_offset[:2]))
            if reach>guard["comply_limit_m"]:self._jog_offset[:2]*=guard["comply_limit_m"]/reach
            changed=True
        elif np.any(self._jog_offset[:2]):
            self._jog_offset[:2]*=.95
        tilt=wrench[3:5];twist=float(np.linalg.norm(tilt))
        if guard["comply_rot_nm_s_per_rad"] and twist>guard["deadband_nm"]:
            self._jog_offset[3:5]+=tilt*(1.-guard["deadband_nm"]/twist)/guard["comply_rot_nm_s_per_rad"]*dt
            angle=float(np.linalg.norm(self._jog_offset[3:5]))
            if angle>guard["comply_limit_rad"]:self._jog_offset[3:5]*=guard["comply_limit_rad"]/angle
            changed=True
        elif np.any(self._jog_offset[3:5]):
            self._jog_offset[3:5]*=.95
        if changed and self._jog_goal is not None and self._live_checker is not None:
            aim=apply_local_delta(self.target,self._jog_offset,self.free_end)
            ik=self.physics.kin.solve(aim,self.backend.desired,self.support,self.anchor,orientation=True,valid=self._live_checker.valid,max_attempts=1,max_evaluations=25,local=True,lock=getattr(self,"_jog_lock",None))
            if ik.success and self._live_checker.edge(self.backend.desired,ik.q):
                self._jog_goal=ik.q.copy()

    def _felt(self,execution,stopped):
        """What a move that felt its way met: how far it got, whether the force stopped it, and the force along the way."""
        travel=float((self.backend.tcp(self.free_end)[:3,3]-execution.origin) @ execution.direction)
        return {"guarded":True,"stopped_by_force":bool(stopped),"travel_m":travel,"peak_force_n":execution.peak_force_n,
                "yielded_m":float(np.linalg.norm(execution.offset)),"force_curve":[list(point) for point in execution.curve]}

    def _feel(self,execution,elapsed):
        """One control period of a move that feels its way: stop on the force against it, yield to the force across it."""
        p=self.backend;guard=execution.guard;force=p.tool_force(self.free_end)
        if force is None:self.stop("活动端的作业部不再报告接触力");return
        along=float(force @ execution.direction);across=force-along*execution.direction;against=-along
        size=float(np.linalg.norm(force));execution.peak_force_n=max(execution.peak_force_n,size)
        tcp=p.tcp(self.free_end)
        if len(execution.curve)<400 and int(elapsed/(self.CONTROL_STEPS*self.config["timestep_s"]))%5==0:
            execution.curve.append((float((tcp[:3,3]-execution.origin) @ execution.direction),against))
        if size>guard["abort_force_n"]:
            self.last_execution={"success":False,**self._felt(execution,True)}
            self.stop(f"接触力 {size:.1f} N 超过上限 {guard['abort_force_n']:.0f} N");return
        if guard["stop_force_n"] is not None and against>=guard["stop_force_n"]:
            # Stay where it has got to, no longer pressing on.
            p.desired=p.q.copy();p.desired_velocity=np.zeros(7)
            goal=execution.plan.target.copy();goal[:3,3]+=execution.offset;pe,re=pose_error(tcp,goal)
            self.last_execution={"success":True,"position_error_m":pe,"orientation_error_rad":re,"sim_duration_s":elapsed,**self.motion.report(),**self._felt(execution,True),"contact_force_n":against}
            self.event("execution_completed",**{key:value for key,value in self.last_execution.items() if key!="force_curve"})
            self.execution=None;self.phase="IDLE"
            self.message=f"遇 {against:.1f} N 阻力后停止：行程 {self.last_execution['travel_m']*1000:.1f} mm";return
        if guard["comply_n_s_per_m"]:
            push=float(np.linalg.norm(across))
            if push>guard["deadband_n"]:
                execution.offset=execution.offset+across*(1-guard["deadband_n"]/push)/guard["comply_n_s_per_m"]*self.CONTROL_STEPS*self.config["timestep_s"]
                reach=float(np.linalg.norm(execution.offset))
                if reach>guard["comply_limit_m"]:execution.offset*=guard["comply_limit_m"]/reach
                jacobian=self.physics.kin.pose_and_jacobian(p.desired-execution.dq,self.support,self.anchor)[1]
                execution.dq=jacobian.T @ np.linalg.solve(jacobian @ jacobian.T+1e-6*np.eye(6),np.r_[execution.offset,0,0,0])

    #: How long the new end must hold steady before the old support lets go, and how long that may take to show.
    CONFIRM_S=.25
    #: How little the end may still move from one step to the next for a surveyed seat to count as settled.
    SURVEY_STILL_M=2e-6
    SURVEY_STILL_RAD=2e-6
    CONFIRM_TIMEOUT_S=3.

    def _hand_over(self,now):
        """The three steps of a handover: clamp the new end, confirm that it bears, open the old support."""
        p=self.backend;new=self.transfer;locks=p.clamps;limits=self.config.clamp
        if self.transfer_stage=="clamping":
            lock=locks[new]
            if lock["state"]=="failed":
                # A lock that finds nothing where an anchor was only drawn says nothing against the anchor.
                if self.surveying is None:self.bad_anchors.add(self.anchor_ids[new])
                self.event("clamp_failed",end=new,anchor_id=self.anchor_ids[new],reason=lock["detail"])
                self.stop(f"{new} 端夹紧失败：{lock['detail']}")
            elif lock["state"]=="clamped":
                p.desired=p.q.copy();p.desired_velocity=np.zeros(7)
                if self.surveying is not None:
                    # The lock has drawn the end onto the seat: from here that is where the fixture is.
                    self.anchors[new]=p.tcp(new).copy();self.backend.register(new,self.anchors[new])
                self.transfer_stage="confirming";self.transfer_started=now;self.transfer_stable_since=None
                self.message=f"{new} 端已夹紧，确认承载"
            elif now-self.transfer_started>limits["timeout_s"]+5:
                self.stop("锚点夹紧超时")
        elif self.transfer_stage=="confirming":
            lock=locks[new]
            ep,er=pose_error(p.tcp(new),self.anchors[new])
            if self.surveying is not None:
                # The lock drew the end onto a seat the joints were not aimed at, and both ends are now held: the joints are let go to where
                # that leaves them, again and again until nothing moves, so that the joint angles say where the seat is. Until then nothing is confirmed.
                p.hold();self.anchors[new]=p.tcp(new).copy();p.register(new,self.anchors[new])
                if ep>self.SURVEY_STILL_M or er>self.SURVEY_STILL_RAD:self.transfer_stable_since=None;ep=1.
            bearing=lock["state"]=="clamped" and limits["torque_hold_lo_nm"]<=lock["torque_nm"]<=limits["torque_hold_hi_nm"]
            if bearing and ep<.003 and er<np.deg2rad(2) and np.max(np.abs(p.qvel))<np.deg2rad(2):
                if self.transfer_stable_since is None:self.transfer_stable_since=now
                if now-self.transfer_stable_since>=self.CONFIRM_S:
                    old=self.support
                    seat,found=self._measure(new)
                    if self.surveying is not None:
                        station=self.scene.anchor(self.surveying);drawn=station.pose.copy()
                        station.pose=found;station.surveyed=True;self.sightings.pop(station.id,None);self.anchors[new]=seat.copy();self.backend.register(new,seat);self.surveying=None
                        moved,turned=pose_error(found,drawn)
                        self.event("anchor_surveyed",anchor_id=station.id,pose=found.tolist(),drawn_pose=drawn.tolist(),off_drawing_m=moved,off_drawing_rad=turned)
                    p.desired=p.q.copy();p.desired_velocity=np.zeros(7)
                    self.release(old)
                    # From here the new end is the support. The old one may not move until its lock has opened fully.
                    self.support=new;self._live_checker=None;self.revision+=1
                    self.transfer_stage="releasing";self.transfer_started=now
                    self.message=f"{new} 端承载已确认，松开 {old} 端"
                    self.event("support_confirmed",end=new,anchor_id=self.anchor_ids[new],hold_torque_nm=lock["torque_nm"],position_error_m=ep,orientation_error_rad=er)
            else:
                self.transfer_stable_since=None
            if self.transfer_stage=="confirming" and now-self.transfer_started>self.CONFIRM_TIMEOUT_S:
                self.stop("锚点承载确认超时")
        else:
            old=self.free_end;lock=locks[old]
            if lock["state"]=="released":
                ep,er=pose_error(p.tcp(new),self.anchors[new])
                self.transfer=None;self.transfer_stage=None;self.phase="IDLE"
                self.physics.sync_anchors([self.anchor_ids[e] for e,a in self.attached.items() if a])
                self.target=p.tcp(self.free_end)
                self.physics.set_target(self.target)
                self.message=f"交接完成：{new} 端支撑，{old} 端可运动"
                self.event("support_transferred",old=old,new=new,anchor_id=self.anchor_ids[new],position_error_m=ep,orientation_error_rad=er,verification="lock_torque_window_and_pose")
            elif now-self.transfer_started>limits["max_travel_deg"]/limits["release_speed_deg_s"]+10:
                self.stop("原支撑端松开超时")

    def snapshot(self):
        p=self.backend;support=inverse(self.anchor)
        return {"schema":SCHEMA,"source":p.source,"sim_time_s":p.time,"stale":p.stale,"takeover":self.takeover,
                "ee_pose_support":(support @ p.tcp(self.free_end)).tolist(),"command_ee_support":(support @ self.physics.kin.free_pose(p.desired,self.support,self.anchor)).tolist(),"scene_id":self.scene.id,"support":self.support,"free_end":self.free_end,"phase":self.phase,"transfer_stage":self.transfer_stage,"attached":self.attached,"anchor_ids":self.anchor_ids.copy(),"prop_held":self.prop_held,"q_rad":p.q.tolist(),"qd_rad_s":p.qvel.tolist(),"command_q_rad":p.desired.tolist(),"command_qd_rad_s":p.desired_velocity.tolist(),"actuator_torque_nm":p.torque.tolist(),"clamp":p.clamps,"tcp_A_world":p.tcp("A").tolist(),"tcp_B_world":p.tcp("B").tolist(),"target_world":self.target.tolist(),"message":self.message,"revision":self.revision,"motion":self.motion.snapshot(),"intent_source":self.intent_source,"tools":self.tools,"holders":{holder["id"]:holder["tool"] for holder in self.scene.holders},"assist":{"on":self.assist_on,"anchor":self.assist_anchor},"jaw":p.jaws,"sockets":p.sockets,"wings":p.wings,"anchors_failed":sorted(self.bad_anchors),"tool_force_n":{end:None if (force:=p.tool_force(end)) is None else force.tolist() for end in "AB"},
                "ee_wrench_local":{end:None if (wrench:=p.end_wrench(end)) is None else wrench.tolist() for end in "AB"},
                "objects":{item["id"]:{"pose":p.object_pose(item["id"]).tolist(),"held":item["held"]["end"] if item["held"] else None,"seated":item["held"] is None and item["at"] is None,"slot":item["slot"],"faulty":item["faulty"]} for item in self.scene.objects},
                "fiducial_local":self.fiducial(),"stand_off":self.standing_off,
                "frame":"scene","environment":dict(self.environment),"host":p.host_state(),"velocity_limit_rad_s":float(self.config.vmax)}

    def demo_target(self,index):
        # Reachable task fixtures, NOT replayed joint commands. Every leg goes
        # through the same pose IK, collision planner and dynamic executor.
        anchor_id=self.scene.route[index%len(self.scene.route)]
        return self.scene.anchor(anchor_id).mate(self.free_end)
