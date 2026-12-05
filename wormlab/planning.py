from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np

from .config import RobotConfig
from .kinematics import IKResult, Kinematics, pose_error, validate_pose
from .reaction import Reaction
from .scene import CollisionChecker,Physics
from .scenarios import Anchor
from .planning_stats import CURRENT,PlanningStats,count
from .posture import Posture,outward


# A waypoint repeated in a path is a deliberate stop of this long.
DWELL_S=.25
# At a corner the commanded joint velocity changes direction at once. The speed
# through it is held low enough that the change is what the acceleration limit
# would produce within this time.
CORNER_BLEND_S=.05


@dataclass
class Trajectory:
    """Timing along a joint path, moving through waypoints without stopping.

    The path is the straight joint-space segments between ``points``, exactly;
    only the speed along it is planned. Speed is measured as that of the
    fastest joint, so the joint speed and acceleration limits bound it directly.
    It is zero at the two ends and at repeated waypoints, is limited at corners
    by how sharply the path turns, and otherwise accelerates, cruises and
    brakes at the limits. ``speeds`` is the speed at each waypoint.
    """
    points: np.ndarray
    durations: np.ndarray
    starts: np.ndarray
    speeds: np.ndarray
    speed_limit: float
    acceleration: float

    @classmethod
    def build(cls, points, vmax, amax):
        points=np.asarray(points,dtype=float)
        if points.ndim != 2 or points.shape[1] != 7 or len(points)<2 or not np.isfinite(points).all():
            raise ValueError("轨迹至少需要两个七轴有限路点")
        if vmax<=0 or amax<=0:
            raise ValueError("轨迹限速必须为正")
        steps=np.diff(points,axis=0);lengths=np.max(np.abs(steps),axis=1);moving=lengths>1e-12
        directions=np.where(moving[:,None],steps/np.where(moving,lengths,1)[:,None],0)
        limit=np.full(len(points),float(vmax));limit[0]=limit[-1]=0
        for i in range(1,len(points)-1):
            if not (moving[i-1] and moving[i]):limit[i]=0;continue
            turn=float(np.max(np.abs(directions[i]-directions[i-1])))
            if turn>1e-12:limit[i]=min(vmax,amax*CORNER_BLEND_S/turn)
        speeds=limit.copy()
        for i in range(len(lengths)):speeds[i+1]=min(speeds[i+1],np.sqrt(speeds[i]**2+2*amax*lengths[i]))
        for i in reversed(range(len(lengths))):speeds[i]=min(speeds[i],np.sqrt(speeds[i+1]**2+2*amax*lengths[i]))
        trajectory=cls(points,np.zeros(len(lengths)),np.zeros(len(points)),speeds,float(vmax),float(amax))
        trajectory.durations=np.array([sum(phases[:3]) for phases in trajectory._profile])
        trajectory.starts=np.r_[0.,np.cumsum(trajectory.durations)]
        return trajectory

    def __post_init__(self):
        # Fixed once the waypoints and their speeds are known; sampling reads these.
        steps=np.diff(np.asarray(self.points,dtype=float),axis=0)
        self._lengths=np.max(np.abs(steps),axis=1)
        self._directions=steps/np.where(self._lengths>1e-12,self._lengths,1)[:,None]
        self._profile=[self._phases(i) for i in range(len(steps))]

    def _phases(self,i):
        """Times spent accelerating, cruising and braking on segment i, and its peak speed."""
        length=float(self._lengths[i])
        if length<=1e-12:return DWELL_S,0.,0.,0.
        a=float(self.acceleration);v0=float(self.speeds[i]);v1=float(self.speeds[i+1])
        peak=np.sqrt(min(float(self.speed_limit)**2,(2*a*length+v0*v0+v1*v1)/2))
        cruise=max(0.,length-(peak*peak-v0*v0)/(2*a)-(peak*peak-v1*v1)/(2*a))
        return float((peak-v0)/a),float(cruise/peak),float((peak-v1)/a),float(peak)

    @property
    def duration(self):
        return float(self.starts[-1])

    def sample(self,t):
        if t<=0:
            return self.points[0].copy(),np.zeros(7)
        if t>=self.starts[-1]:
            return self.points[-1].copy(),np.zeros(7)
        i=min(int(np.searchsorted(self.starts,t,side="right")-1),len(self.durations)-1)
        length=self._lengths[i]
        if length<=1e-12:
            return self.points[i].copy(),np.zeros(7)
        rise,cruise,fall,peak=self._profile[i]
        a=float(self.acceleration);v0=float(self.speeds[i]);u=t-self.starts[i]
        if u<rise:
            travelled=v0*u+a*u*u/2;speed=v0+a*u
        elif u<rise+cruise:
            travelled=(peak*peak-v0*v0)/(2*a)+peak*(u-rise);speed=peak
        else:
            w=u-rise-cruise
            travelled=(peak*peak-v0*v0)/(2*a)+peak*cruise+peak*w-a*w*w/2;speed=peak-a*w
        direction=self._directions[i]
        return self.points[i]+direction*min(travelled,length),direction*max(speed,0.)


@dataclass
class PlanResult:
    success: bool
    message: str
    ik: IKResult | None = None
    trajectory: Trajectory | None = None
    method: str = ""
    elapsed_s: float = 0
    collision_checks: int = 0
    target: np.ndarray | None = None
    support: str = "A"
    orientation: bool = True
    diagnostics: dict = field(default_factory=dict)


def path_motion(kin,points,support,anchor):
    """How much a joint path turns each joint and how far it sweeps the arm.

    The sweep is the distance travelled by whichever point of the chain moves
    farthest at each moment, summed along the path, in metres.
    """
    points=np.asarray(points,dtype=float)
    rotation=np.abs(np.diff(points,axis=0)).sum(axis=0)
    sweep=0.;previous=kin.world(points[0],support,anchor).points
    for a,b in zip(points[:-1],points[1:]):
        steps=max(1,int(np.ceil(np.max(np.abs(b-a))/np.deg2rad(2))))
        for fraction in np.linspace(0,1,steps+1)[1:]:
            chain=kin.world(a+(b-a)*fraction,support,anchor).points
            sweep+=float(np.max(np.linalg.norm(chain-previous,axis=1)));previous=chain
    return {"rotation_rad":rotation.tolist(),"sweep_m":sweep}


def execution_path_is_clear(config, result, anchor, scene, payload, *, cancel=None):
    """Independently recheck the planned joint edges before execution."""
    checker = CollisionChecker(config, result.support, anchor, scene, payload=payload)
    points = result.trajectory.points
    for a, b in zip(points[:-1], points[1:]):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("已取消执行路径复检")
        if not checker.edge(a, b):
            return False
    return True


def _shorten(path,checker,rng,clearance,rounds=120):
    """Replace stretches of the path by straight segments wherever one keeps clearance."""
    path=[np.asarray(q,dtype=float) for q in path]
    for _ in range(rounds):
        if len(path)<3:break
        lengths=np.array([np.linalg.norm(b-a) for a,b in zip(path[:-1],path[1:])]);total=float(lengths.sum())
        if total<1e-9:break
        # Two points anywhere along the path, not only at its corners.
        first,second=np.sort(rng.uniform(0,total,2));ends=np.cumsum(lengths)
        i=int(np.searchsorted(ends,first));j=int(np.searchsorted(ends,second))
        if i==j:continue
        a=path[i]+(path[i+1]-path[i])*(1-(ends[i]-first)/lengths[i])
        b=path[j]+(path[j+1]-path[j])*(1-(ends[j]-second)/lengths[j])
        # The cut leaves a stub of the old edge at either end. Each is checked as its own edge, so that
        # every edge of the result is one that passed, not merely part of one that did.
        if checker.edge(a,b,clearance) and checker.edge(path[i],a,clearance) and checker.edge(b,path[j+1],clearance):path=path[:i+1]+[a,b]+path[j+1:]
    simple=[path[0]]
    for q in path[1:]:
        if np.linalg.norm(q-simple[-1])>1e-9:simple.append(q)
    return np.asarray(simple)


def rrt_connect(start,goal,checker,limits,*,seed=11,max_iterations=1800,cancel=None,clearance=None):
    """Bidirectional tree search, then shortening, between two valid configurations."""
    rng=np.random.default_rng(seed)
    start=np.asarray(start,dtype=float);goal=np.asarray(goal,dtype=float)
    trees=[[(start.copy(),-1)],[(goal.copy(),-1)]]
    step=.22
    low=np.minimum(start,goal);high=np.maximum(start,goal)
    def extend(tree,target):
        count('rrt_extensions')
        positions=np.asarray([q for q,_ in tree])
        nearest=int(np.argmin(np.linalg.norm(positions-target,axis=1)))
        q=tree[nearest][0]
        d=np.linalg.norm(target-q)
        new=target.copy() if d<=step else q+(target-q)*step/d
        if not checker.edge(q,new,clearance):
            return None,False
        tree.append((new,nearest))
        count('rrt_nodes')
        return len(tree)-1,d<=step
    def branch(tree,index):
        result=[]
        while index>=0:
            result.append(tree[index][0]); index=tree[index][1]
        return result[::-1]
    for i in range(max_iterations):
        count('rrt_iterations')
        if cancel is not None and cancel.is_set():
            raise InterruptedError("已取消规划")
        left=i%2; right=1-left
        # Search around the two ends first and widen only as far as needed:
        # a detour should not wind joints that both ends agree on.
        pad=.3+2.7*i/max_iterations
        box_low=np.maximum(limits[:,0],low-pad);box_high=np.minimum(limits[:,1],high+pad)
        target=trees[right][-1][0] if rng.random()<.15 else rng.uniform(box_low,box_high)
        idx,_=extend(trees[left],target)
        if idx is None:
            continue
        while True:
            other,reached=extend(trees[right],trees[left][idx][0])
            if other is None:
                break
            if reached:
                a=branch(trees[left],idx); b=branch(trees[right],other)
                path=a+b[-2::-1] if left==0 else b+a[-2::-1]
                return _shorten(path,checker,rng,clearance)
    return None


# Tree-search budgets, in rounds: every posture gets a short search before any
# gets a long one, so an easy path to a good posture is found first.
DETOUR_ROUNDS=(600,2400)


def detour(start,goal,checker,limits,*,seed,budget,cancel=None):
    """A path around what blocks the straight move, with as much room as can be had.

    The search first asks for several times the minimum clearance and settles
    for the minimum only when no such path is found.
    """
    for factor in (4,2,1):
        clearance=checker.clearance_m*factor
        if checker.spare(start,clearance)[0]<0 or checker.spare(goal,clearance)[0]<0:continue
        path=rrt_connect(start,goal,checker,limits,seed=seed,cancel=cancel,clearance=clearance,max_iterations=budget)
        if path is not None:return path
    return None


def reach(start,goals,checker,limits,*,seed,cancel=None):
    """Path to the first reachable goal, goals being produced in order of preference.

    Goals are taken one at a time, so the work of producing a later goal is
    spent only when the earlier ones cannot be reached quickly. Returns the
    goal's index, the path and whether it is a detour.
    """
    seen=[]
    for index,goal in enumerate(goals):
        seen.append(goal)
        if checker.edge(start,goal):return index,np.asarray([start,goal]),False
        path=detour(start,goal,checker,limits,seed=seed+index*13,budget=DETOUR_ROUNDS[0],cancel=cancel)
        if path is not None:return index,path,True
    for budget in DETOUR_ROUNDS[1:]:
        for index,goal in enumerate(seen):
            path=detour(start,goal,checker,limits,seed=seed+index*13,budget=budget,cancel=cancel)
            if path is not None:return index,path,True
    return None,None,False


def _plan_joint_path(config: RobotConfig,q0,target,support,anchor,*,orientation=True,cancel=None,scene=None,payload=None,reaction=None,weights=None,gravity=None,lock=None,onward=None):
    started=time.perf_counter()
    checker=CollisionChecker(config,support,anchor,scene,payload=payload)
    status=checker.check(q0)
    if not status.valid:
        return PlanResult(False,"起点不可执行："+status.reason,elapsed_s=time.perf_counter()-started,target=target,support=support,orientation=orientation)
    kin=Kinematics(config)
    # Every way of reaching the target, best posture first.
    posture=Posture(kin,support,anchor,q0,[outward(anchor,support)],reaction,weights,gravity)
    if lock is None:candidates=[ik for ik in posture.solutions(target,orientation,cancel) if checker.valid(ik.q)]
    else:
        # One joint held where it is leaves six for the six freedoms of the target: a few separate solutions, found from the usual starts.
        candidates=[]
        for start in posture.starts():
            ik=kin.solve(target,start,support,anchor,orientation=orientation,max_attempts=1,cancel=cancel,lock=lock)
            # Brought exactly onto the target, as the unlocked solutions are.
            if ik.success:ik=kin.solve(target,ik.q,support,anchor,orientation=orientation,valid=checker.valid,max_attempts=1,cancel=cancel,local=True,lock=lock)
            if ik.success and all(np.max(np.abs(ik.q-other.q))>np.deg2rad(5) for other in candidates):candidates.append(ik)
        candidates.sort(key=lambda ik:posture.cost(ik.q))
    # The target is only the start of a straight move in: a way of standing there that cannot make that move is no use.
    if onward is not None:candidates=[ik for ik in candidates if _linear_cartesian(kin,checker,ik.q,target,onward,support,anchor,cancel=cancel,lock=lock,tolerance=LINE_TOLERANCE_M)[0] is not None]
    if not candidates:
        return PlanResult(False,"未找到满足精度、限位及安全间隙的逆解；可调整朝向或目标",elapsed_s=time.perf_counter()-started,collision_checks=checker.calls,target=target,support=support,orientation=orientation)
    # An end still seated in the anchor it has just left can only come out along that anchor's axis.
    # Where no straight move leads to the target from there, it is pulled out first and the way is sought from outside.
    lead=[];start=q0
    if scene is not None and not scene.legacy and payload is None and not any(checker.edge(q0,c.q) for c in candidates):
        source,_,path,_,error,_=_withdrawal(kin,checker,q0,support,anchor,scene,cancel)
        if source is not None:
            if path is None:
                return PlanResult(False,"旧锚点退出失败："+error,ik=candidates[0],elapsed_s=time.perf_counter()-started,collision_checks=checker.calls,target=target,support=support,orientation=orientation)
            lead=list(path[:-1]);start=np.asarray(path[-1],dtype=float)
    chosen,points,around=reach(start,(c.q for c in candidates),checker,config.limits,seed=11,cancel=cancel)
    if points is not None:
        ik=candidates[chosen];method="RRT-Connect 绕障路径" if around else "直接路径"
        if lead:points=np.asarray([*lead,*points]);method="沿旧锚点法线退出 → "+method
    if points is None:
        return PlanResult(False,"逆解存在，但未在规划预算内找到无碰撞路径",ik=candidates[0],elapsed_s=time.perf_counter()-started,collision_checks=checker.calls,target=target,support=support,orientation=orientation)
    if any(not checker.edge(a,b) for a,b in zip(points[:-1],points[1:])):
        return PlanResult(False,"最终轨迹碰撞复检失败",ik=ik,elapsed_s=time.perf_counter()-started,target=target,support=support,orientation=orientation)
    trajectory=Trajectory.build(points,config.vmax,config.amax)
    return PlanResult(True,"规划通过，可在仿真中执行",ik,trajectory,method,time.perf_counter()-started,checker.calls,target,support,orientation,{"motion_clearance_m":checker.clearance_m,"continuous_collision_detection":True})


DOCK_STANDOFF_M=.08
DOCK_CARTESIAN_STEP_M=.005
DOCK_LINE_TOLERANCE_M=.0003
DOCK_ORIENTATION_TOLERANCE_RAD=np.deg2rad(.5)


def _linear_cartesian(kin,checker,q0,start,end,support,anchor,*,cancel=None,lock=None,tolerance=None):
    """Follow a fixed-attitude Cartesian segment, retaining a local IK branch.

    Joint interpolation between the IK samples is checked against the Cartesian
    line as well as collision. A failure never falls back to a joint-space move.
    """
    tolerance=DOCK_LINE_TOLERANCE_M if tolerance is None else tolerance
    distance=float(np.linalg.norm(end[:3,3]-start[:3,3]))
    count=max(1,int(np.ceil(distance/DOCK_CARTESIAN_STEP_M-1e-9)))
    points=[np.asarray(q0).copy()];last_ik=None;max_line=0.;max_angle=0.
    direction=end[:3,3]-start[:3,3]
    unit=direction/max(distance,1e-12)
    fractions=list(np.linspace(0,1,count+1)[1:]);previous=0.;i=0
    while i<len(fractions):
        if cancel is not None and cancel.is_set():raise InterruptedError("已取消规划")
        fraction=fractions[i];target=end.copy();target[:3,3]=start[:3,3]+direction*fraction
        ik=kin.solve(target,points[-1],support,anchor,orientation=True,valid=checker.valid,max_attempts=1,max_evaluations=100,cancel=cancel,local=True,lock=lock)
        error="";segment_line=0.;segment_angle=0.
        if not ik.success:error="直线对接路点不可达或碰撞"
        elif np.max(np.abs(ik.q-points[-1]))>np.deg2rad(12):error="直线对接逆解分支变化过大"
        elif not checker.edge(points[-1],ik.q):error="直线对接段碰撞检查未通过"
        else:
            for f in np.linspace(0,1,9):
                pose=kin.free_pose(points[-1]+f*(ik.q-points[-1]),support,anchor)
                along=float(np.dot(pose[:3,3]-start[:3,3],unit)) if distance>1e-12 else 0.
                closest=start[:3,3]+np.clip(along,0,distance)*unit
                line=float(np.linalg.norm(pose[:3,3]-closest));_,angle=pose_error(pose,target)
                segment_line=max(segment_line,line);segment_angle=max(segment_angle,angle)
            if segment_line>tolerance or segment_angle>DOCK_ORIENTATION_TOLERANCE_RAD:
                error=f"关节插值偏离直线通道（{segment_line*1000:.3f}mm / {np.rad2deg(segment_angle):.3f}°）"
        if error:
            # Locally refine high-curvature or near-singular parts of the IK
            # curve. Keep every bound; never replace the line with a detour.
            if distance*(fraction-previous)>.0006 and len(fractions)<256:
                fractions.insert(i,(previous+fraction)/2);continue
            return None,ik,error+"，拒绝执行",{}
        max_line=max(max_line,segment_line);max_angle=max(max_angle,segment_angle)
        points.append(ik.q.copy());last_ik=ik;previous=fraction;i+=1
    return np.asarray(points),last_ik,"",{"max_planned_lateral_error_m":max_line,"max_planned_orientation_error_rad":max_angle}


def _withdrawal(kin,checker,q,support,anchor,scene,cancel=None):
    """The straight pull out of the socket the free end still sits in, or the docking corridor it has only partly left.

    Returns that anchor (None when the end is free), the pose it is pulled
    out to, and the line planned for it with its solution, error and figures.
    """
    end="B" if support=="A" else "A";current=kin.free_pose(q,support,anchor)
    source=next((a for a in scene.anchors if pose_error(current,a.mate(end))[0]<.004 and pose_error(current,a.mate(end))[1]<np.deg2rad(3) and np.linalg.norm(a.pose[:3,3]-anchor[:3,3])>.001),None)
    if source is not None:
        retreat=current.copy();axis=source.pose[:3,2]
        retreat[:3,3]=source.mate(end)[:3,3]+DOCK_STANDOFF_M*axis if source.surveyed else current[:3,3]+DOCK_STANDOFF_M*axis
        return (source,retreat,*_linear_cartesian(kin,checker,q,current,retreat,support,anchor,cancel=cancel))
    for a in scene.anchors:
        if np.linalg.norm(a.pose[:3,3]-anchor[:3,3])<=.001:continue
        seat=a.mate(end);axis=a.pose[:3,2];offset=current[:3,3]-seat[:3,3];along=float(offset @ axis)
        across=float(np.linalg.norm(offset-along*axis))
        tol_m=CollisionChecker.ON_AXIS_M if a.surveyed else checker._survey_m
        tol_cos=CollisionChecker.ON_AXIS_COS if a.surveyed else checker._survey_cos
        if -tol_m<=along<DOCK_STANDOFF_M-.001 and across<=tol_m and abs(float(current[:3,2] @ axis))>=tol_cos:
            retreat=current.copy()
            retreat[:3,3]=seat[:3,3]+DOCK_STANDOFF_M*axis if a.surveyed else current[:3,3]+(DOCK_STANDOFF_M-along)*axis
            return (a,retreat,*_linear_cartesian(kin,checker,q,current,retreat,support,anchor,cancel=cancel))
    return None,None,None,None,"",{}


def plan_docking(config,q0,station,support,anchor,*,scene,cancel=None,target_kind="anchor",reaction=None,weights=None,gravity=None):
    """Optional axial withdrawal, checked transit to 80 mm, then axial insertion."""
    started=time.perf_counter();kin=Kinematics(config)
    checker=CollisionChecker(config,support,anchor,scene)
    end="B" if support=="A" else "A"
    target=station.mate(end);normal=station.pose[:3,2].copy()
    hover=target.copy();hover[:3,3]+=DOCK_STANDOFF_M*normal
    identity={"docking_target_id":station.id,"docking_target_kind":target_kind}
    if target_kind=="anchor":identity["docking_anchor_id"]=station.id
    def fail(message,ik=None):
        return PlanResult(False,message,ik=ik,elapsed_s=time.perf_counter()-started,collision_checks=checker.calls,target=target,support=support,diagnostics={**identity,"standoff_m":DOCK_STANDOFF_M,"no_direct_fallback":True})
    if not checker.valid(q0):return fail("起点不可执行："+checker.check(q0).reason)
    points=[np.asarray(q0).copy()];stages=[];planned_errors=[]
    current=kin.free_pose(q0,support,anchor)
    # An unlocked old gripper may still be seated in its former socket. Pull
    # straight out before swinging the arm towards another socket.
    source,retreat,path,ik,error,stats=_withdrawal(kin,checker,points[-1],support,anchor,scene,cancel)
    if source is not None:
        if path is None:return fail("旧锚点退出失败："+error,ik)
        stages.append({"kind":"withdrawal","start_index":0,"end_index":len(path)-1,"anchor_id":source.id,"line_start_world":current[:3,3].tolist(),"line_end_world":retreat[:3,3].tolist(),"rotation_world":current[:3,:3].tolist()})
        points.extend(path[1:]);planned_errors.append(stats)
    # Select a contact configuration that can retract to the hover pose. Merely
    # solving the hover independently can select a redundant branch which hits
    # a limit or collision partway down the insertion line.
    last_error=""
    final_ik=None;approach_path=None;approach_stats=None
    support_station=next((a for a in scene.anchors if pose_error(anchor,a.mate(support))[0]<.001),None)
    future_checker=checker.with_support(end,target) if support_station is not None and target_kind=="anchor" else None
    posture=Posture(kin,support,anchor,points[-1],[outward(anchor,support),normal],reaction,weights,gravity)
    feasible=[]
    def hovers():
        """Hover configurations of the postures that can dock, best posture first."""
        nonlocal last_error
        for candidate in posture.solutions(target,cancel=cancel):
            if cancel is not None and cancel.is_set():raise InterruptedError("已取消规划")
            if not checker.valid(candidate.q):
                # Say so when what is in the way is space nobody has looked at: that is for a person to look at, not a thing to go round.
                detail=checker.check(candidate.q).reason
                if not last_error or "未观测空间" in detail:
                    last_error="对接姿态不满足安全间隙"+("：伸进了没有观测过的空间" if "未观测空间" in detail else f"（{detail}）" if detail else "")
                continue
            reverse,_,error,stats=_linear_cartesian(kin,checker,candidate.q,target,hover,support,anchor,cancel=cancel)
            if reverse is None:last_error=error;continue
            if future_checker is not None:
                old_pose=kin.free_pose(candidate.q,end,target);old_exit=old_pose.copy()
                old_exit[:3,3]+=DOCK_STANDOFF_M*support_station.pose[:3,2]
                future,_,error,_=_linear_cartesian(kin,future_checker,candidate.q,old_pose,old_exit,end,target,cancel=cancel)
                if future is None:last_error="交接后旧端无法沿轴退出："+error;continue
            feasible.append((candidate,reverse[::-1].copy(),stats))
            yield feasible[-1][1][0]
    chosen,transit_points,method_rrt=reach(points[-1],hovers(),checker,config.limits,seed=71,cancel=cancel)
    if transit_points is not None:final_ik,approach_path,approach_stats=feasible[chosen]
    elif feasible:last_error="未找到无碰撞预对准路径"
    if transit_points is None:return fail("80mm 预对准及直线接近不可行："+(last_error or "未找到可执行对接姿态"))
    prealign_start=len(points)-1;points.extend(transit_points[1:])
    stages.append({"kind":"prealignment","start_index":prealign_start,"end_index":len(points)-1})
    # A real stationary interval before the insertion stage, with feedback gate
    # in Controller. All following Cartesian targets retain mating orientation.
    points.append(points[-1].copy())
    approach_start=len(points)-1
    points.extend(approach_path[1:]);planned_errors.append(approach_stats)
    stages.append({"kind":"approach","start_index":approach_start,"end_index":len(points)-1,"anchor_id":station.id,"line_start_world":hover[:3,3].tolist(),"line_end_world":target[:3,3].tolist(),"rotation_world":target[:3,:3].tolist()})
    trajectory=Trajectory.build(points,config.vmax,config.amax)
    if any(not checker.edge(a,b) for a,b in zip(trajectory.points[:-1],trajectory.points[1:])):
        return fail('最终对接轨迹严格碰撞复检未通过，拒绝执行')
    for stage in stages:
        stage["start_s"]=float(trajectory.starts[stage["start_index"]]);stage["end_s"]=float(trajectory.starts[stage["end_index"]])
    diagnostics={**identity,"motion_clearance_m":checker.clearance_m,"continuous_collision_detection":True,"standoff_m":DOCK_STANDOFF_M,"hover_world":hover.tolist(),"planned_support_world":np.asarray(anchor).tolist(),"approach_start_s":float(trajectory.starts[approach_start]),"stages":stages,"next_withdrawal_verified":future_checker is not None,"no_direct_fallback":True,"max_planned_lateral_error_m":max(s["max_planned_lateral_error_m"] for s in planned_errors),"max_planned_orientation_error_rad":max(s["max_planned_orientation_error_rad"] for s in planned_errors)}
    method="80mm 预对准 → 轴向直线对接"+(" · RRT 绕障" if method_rrt else "")
    return PlanResult(True,"预对准、停稳与直线对接路径已通过检查",final_ik,trajectory,method,time.perf_counter()-started,checker.calls,target,support,True,diagnostics)


#: How far a straight move in or out of a coupling may stray from its line. Looser than a docking line; the coupling itself is a placeholder.
LINE_TOLERANCE_M=.001


def _plan_line(config,q0,target,support,anchor,*,cancel=None,scene=None,payload=None,lock=None,pace=1.):
    """A straight move of the free end to a target with its attitude kept, as into and out of a coupling. Never replaced by a way round."""
    started=time.perf_counter();kin=Kinematics(config);checker=CollisionChecker(config,support,anchor,scene,payload=payload)
    def failed(message):return PlanResult(False,message,elapsed_s=time.perf_counter()-started,collision_checks=checker.calls,target=target,support=support)
    status=checker.check(q0)
    if not status.valid:return failed("起点不可执行："+status.reason)
    start=kin.free_pose(q0,support,anchor)
    if pose_error(start,target)[1]>DOCK_ORIENTATION_TOLERANCE_RAD:return failed("直线进退要求末端姿态保持不变")
    path,ik,error,figures=_linear_cartesian(kin,checker,q0,start,target,support,anchor,cancel=cancel,lock=lock,tolerance=LINE_TOLERANCE_M)
    if path is None:return failed("直线进退未通过："+error)
    if len(path)<2:return failed("已在目标位置")
    pace=float(np.clip(pace,.02,1.))
    trajectory=Trajectory.build(path,config.vmax*pace,config.amax*pace)
    return PlanResult(True,"规划通过，可在仿真中执行",ik,trajectory,"直线进退",time.perf_counter()-started,checker.calls,target,support,True,{"motion_clearance_m":checker.clearance_m,"continuous_collision_detection":True,**figures})


def _plan(config: RobotConfig,q0,target,support,anchor,*,orientation=True,cancel=None,scene=None,payload=None,reaction=None,weights=None,gravity=None,lock=None,line=False,onward=None,pace=1.):
    target=validate_pose(target)
    if lock is not None:lock=(int(lock),float(np.asarray(q0,dtype=float)[int(lock)]))
    if line:return _plan_line(config,q0,target,support,anchor,cancel=cancel,scene=scene,payload=payload,lock=lock,pace=pace)
    if lock is not None:return _plan_joint_path(config,q0,target,support,anchor,orientation=orientation,cancel=cancel,scene=scene,payload=payload,reaction=reaction,weights=weights,gravity=gravity,lock=lock,onward=None if onward is None else validate_pose(onward))
    if scene is not None and not scene.legacy and payload is None:
        end="B" if support=="A" else "A"
        if scene.prop:
            grasp=scene.prop_grasp_pose(end);p,r=pose_error(target,grasp)
            if p<1e-6:
                if not orientation or r>=1e-5:return PlanResult(False,"展示牌接口对接必须对齐完整朝向",target=target,support=support)
                station=Anchor("logo_back_center","展示牌背面接口",scene.prop_grasp_pose("A"),"prop")
                return plan_docking(config,q0,station,support,anchor,scene=scene,cancel=cancel,target_kind="prop",reaction=reaction,weights=weights,gravity=gravity)
        for station in scene.anchors:
            if np.linalg.norm(station.pose[:3,3]-anchor[:3,3])<.001:continue
            p,r=pose_error(target,station.mate(end))
            if p<1e-6:
                if not orientation or r>=1e-5:return PlanResult(False,"锚点对接必须对齐完整朝向",target=target,support=support)
                return plan_docking(config,q0,station,support,anchor,scene=scene,cancel=cancel,reaction=reaction,weights=weights,gravity=gravity)
    return _plan_joint_path(config,q0,target,support,anchor,orientation=orientation,cancel=cancel,scene=scene,payload=payload,reaction=reaction,weights=weights,gravity=gravity,onward=None if onward is None else validate_pose(onward))


def plan(config: RobotConfig,q0,target,support,anchor,*,orientation=True,cancel=None,scene=None,payload=None,progress=None,host_mass_kg=None,host_offset=(0,0,0),weights=None,gravity=None,lock=None,line=False,onward=None,pace=1.):
    """Plan a motion of the free end to a target.

    host_mass_kg is the mass of the host while it floats free, None while it
    is held, and host_offset how far it already stands turned from its initial
    attitude. A floating host turns in answer to the arm; the plan then prefers
    postures that leave it nearer that attitude and reports the turn it expects. weights are
    those of the posture cost; None takes the defaults.
    ``gravity`` is the pull the arm stands under, in the scene's frame, for the share of the posture cost that spares the joints under it.

    ``lock`` names a joint, by index, that is to stay where it is. ``line``
    asks for a straight move with the attitude kept, and nothing else.
    ``onward`` is where a straight move is to lead on from the target: with a
    locked joint, only ways of reaching the target that can make it are taken.
    ``pace`` slows a straight move down: the share of the usual speed it is made at.
    """
    stats=PlanningStats(progress);token=CURRENT.set(stats)
    try:
        reaction=None if host_mass_kg is None else Reaction(Physics(config,scene,collision_only=True),support,anchor,host_mass_kg,host_offset)
        result=_plan(config,q0,target,support,anchor,orientation=orientation,cancel=cancel,scene=scene,payload=payload,reaction=reaction,weights=weights,gravity=gravity,lock=lock,line=line,onward=onward,pace=pace)
        if result.success:
            result.diagnostics['motion']=path_motion(Kinematics(config),result.trajectory.points,support,anchor)
            if reaction is not None:result.diagnostics['motion']['host_turn_rad']=reaction.drift(result.trajectory.points).tolist()
        snapshot=stats.snapshot();result.diagnostics['computations']=snapshot
        result.collision_checks=snapshot['collision_checks'];result.elapsed_s=snapshot['elapsed_s']
        return result
    finally:
        try:stats.publish(force=True)
        finally:CURRENT.reset(token)


def restore(config: RobotConfig,q0,turn,support,anchor,*,host_mass_kg,cancel=None,scene=None,payload=None,progress=None):
    """Plan a closed joint motion that turns a free-floating host by about `turn`.

    turn is the rotation still wanted of the host, as a rotation vector in its
    own frame. The arm ends where it began; one such motion removes part of the
    turn, and the caller repeats it against what is then measured.
    """
    stats=PlanningStats(progress);token=CURRENT.set(stats)
    try:
        started=time.perf_counter();q0=np.asarray(q0,dtype=float);kin=Kinematics(config)
        checker=CollisionChecker(config,support,anchor,scene,payload=payload)
        target=kin.free_pose(q0,support,anchor)
        def result(success,message,trajectory=None,diagnostics=None):
            snapshot=stats.snapshot()
            return PlanResult(success,message,None,trajectory,"回正基座",snapshot['elapsed_s'],snapshot['collision_checks'],target,support,True,{**(diagnostics or {}),"computations":snapshot})
        if not checker.valid(q0):return result(False,"起点不可执行："+checker.check(q0).reason)
        reaction=Reaction(Physics(config,scene,collision_only=True),support,anchor,host_mass_kg)
        # An end still seated in the anchor it has just left can only come out along that anchor's axis.
        # It is pulled out first, and the loop is made from there.
        points=[q0];turn=np.asarray(turn,dtype=float)
        source,_,path,_,error,_=_withdrawal(kin,checker,q0,support,anchor,scene,cancel)
        if source is not None:
            if path is None:return result(False,"旧锚点退出失败："+error)
            points=list(path);turn=turn-reaction.drift(path);target=kin.free_pose(points[-1],support,anchor)
        found=reaction.counter(points[-1],turn,checker,config.limits,cancel)
        if found is None:return result(False,"当前姿态下没有能减小基座偏转且不碰撞的回环动作")
        corners,expected=found
        trajectory=Trajectory.build([*points,*corners[1:]],config.vmax,config.amax)
        if any(not checker.edge(a,b) for a,b in zip(trajectory.points[:-1],trajectory.points[1:])):
            return result(False,"回正轨迹碰撞复检失败")
        motion=path_motion(kin,trajectory.points,support,anchor);motion['host_turn_rad']=reaction.drift(trajectory.points).tolist()
        return result(True,"回正动作已通过检查",trajectory,{"motion":motion,"restoring_turn_rad":np.asarray(turn,dtype=float).tolist(),"motion_clearance_m":checker.clearance_m,"continuous_collision_detection":True})
    finally:
        try:stats.publish(force=True)
        finally:CURRENT.reset(token)
