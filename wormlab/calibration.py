"""Finding out where the anchors of a bench really stand.

A scene drawn from plans says where the anchors ought to be. Built, they
stand a little off. Before the planner can be trusted on a bench, a person
takes the robot round it once by hand, seating each end by eye, and every
handover measures one thing: where the anchor the new end is locked to
stands, seen from the anchor the old support is on, by the joint angles
alone. Round a loop these measurements say more than is needed to place the
anchors, and do not quite agree; the anchors are placed where they agree
best.

Here is the bench to try this on in simulation, a world whose anchors are
moved off the drawing by amounts that are known; the adjustment; the scene
that comes of it; and the comparison with how the world really stands,
which only a simulation can make.

What comes of a calibration is a scene for a person to look over. Nothing
here puts it in the place of the drawing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import space
from .backend.bench import BenchBackend
from .config import ROOT,RobotConfig
from .controller import Controller
from .intent import Refused,Survey,Transfer
from .kinematics import inverse,pose_error,rotation_vector,transform
from .operators import dock_by_hand
from .scenarios import SceneSpec,load_scene
from .skills import Runner,make

SCHEMA="wormlab.calibration/1"
#: How far the anchors of a bench are moved off the drawing: across their surface and out of it, about their own axis and tilted.
RANGES={"shift_m":.012,"lift_m":.003,"yaw_deg":4.,"tilt_deg":.8,"status":"placeholder_pending_real_bench"}
#: How far off the bench's stand-in for a camera sees the mark on an anchor: in position and in attitude, one standard deviation.
SIGHTING={"position_m":.0003,"angle_deg":.2,"status":"placeholder_for_marker_detection"}
#: How far a handover's measurement is taken to be off, for weighing position against attitude in the adjustment.
SIGMA_M=.0005
SIGMA_RAD=float(np.deg2rad(.05))
#: A beam nobody drew, hung across a bench: how far out from the anchors' seats it hangs, how thick it is and how long.
#: It hangs above where a hand takes the robot from anchor to anchor, and in the way of the arc the planner would take.
BEAM={"out_m":.72,"thick_m":.08,"long_m":1.,"status":"placeholder_for_an_undrawn_obstacle"}
#: How many times the usual clearance is kept in a scene just calibrated, until the robot has been run in it.
FIRST_RUN_CLEARANCE=2.


#: Where the drawings of benches to calibrate on are kept: scenes that are not in the list of scenes to open.
BENCHES=ROOT/"scenes"/"benches"


def bench(base="ground_rectangle",seed=0,ranges=None,beam=False):
    """A bench to calibrate on: the drawing, the world as it really stands, and by how much each anchor is off.

    ``base`` names the drawing: one of those kept for the purpose under ``scenes/benches``, a scene of the list, or a scene file.
    The anchor the robot starts on is the datum and stands as drawn. Every
    other is moved, by amounts drawn from the seed, and is marked in the
    drawing as not surveyed. With ``beam`` the world also has a beam hung
    across the bench that the drawing knows nothing of.
    """
    limits={**RANGES,**(ranges or {})};rng=np.random.default_rng(seed);scene=load_scene(next((path for path in (BENCHES/f"{base}.json",ROOT/"scenes"/f"{base}.json") if path.is_file()),Path(base)))
    drawing=scene.to_dict();world=scene.to_dict();off={}
    for drawn,real in zip(drawing["anchors"],world["anchors"]):
        if drawn["id"]==scene.start_anchor:continue
        shift=np.r_[rng.uniform(-limits["shift_m"],limits["shift_m"],2),rng.uniform(-limits["lift_m"],limits["lift_m"])]
        turn=np.r_[rng.uniform(-limits["tilt_deg"],limits["tilt_deg"],2),rng.uniform(-limits["yaw_deg"],limits["yaw_deg"])]
        real["pose"]=(np.asarray(drawn["pose"],dtype=float) @ transform(Rotation.from_euler("xyz",turn,degrees=True).as_matrix(),shift)).tolist()
        drawn["surveyed"]=False;off[drawn["id"]]={"shift_m":shift.tolist(),"turn_deg":turn.tolist()}
    if beam:
        # Out from the middle of the anchors along the way they face, lying across the shorter side of the bench.
        seats=np.array([anchor.pose[:3,3] for anchor in scene.anchors]);out=np.mean([anchor.pose[:3,2] for anchor in scene.anchors],axis=0);out=np.round(out/np.linalg.norm(out))
        spans=np.where(np.abs(out)>.5,np.inf,np.ptp(seats,axis=0));along=int(np.argmin(spans));half=np.full(3,BEAM["thick_m"]/2);half[along]=BEAM["long_m"]/2
        world["obstacles"]=world["obstacles"]+[{"name":"beam","type":"box","position":(seats.mean(axis=0)+BEAM["out_m"]*out).tolist(),"size":half.tolist(),"color":[.85,.2,.55,1]}]
    base=Path(base).stem
    drawing.update(id=f"{base}_drawing",name=scene.name+"（图纸）",description="按图纸画的实验台：除起始锚点外，锚点位姿都没有标定")
    world.update(id=f"{base}_bench_{seed}",name=scene.name+f"（实验台 {seed}）",description="实验台实际的样子：锚点相对图纸有偏差")
    return SceneSpec.from_dict(drawing),SceneSpec.from_dict(world),off


def stand(believed,world,config=None):
    """The robot on a bench: the controller works on the scene it believes, the simulation runs the world as it stands."""
    config=config or RobotConfig()
    return Controller(config=config,scene=believed,backend=BenchBackend(config,world))


def look(c,world,rng,only=None,again=False):
    """Tell the controller where the anchors it has only a drawing of are seen to stand, as a camera finding their marks would.

    Here that is the world's own answer, a little off: a stand-in until marks are found in the end camera's picture. An anchor seen before is not looked for again unless asked.
    """
    for station in c.scene.anchors:
        if station.surveyed or only is not None and station.id not in only or station.id in c.sightings and not again:continue
        off=transform(Rotation.from_rotvec(rng.normal(0,np.deg2rad(SIGHTING["angle_deg"]),3)).as_matrix(),rng.normal(0,SIGHTING["position_m"],3))
        c.anchor_seen(station.id,c.backend.locate(world.anchor(station.id).pose) @ off,"bench")


def walk_by_hand(c,world,route=None,seed=0,**skill):
    """Have the scripted operator take the robot round a route by hand, with the docking assist on, seating each end on the anchor it sees. Returns what became of each handover.

    An anchor not yet surveyed is surveyed; one that is, is docked to as usual, which closes the loop. Before each handover the controller
    is told where the anchor has been seen to stand, as a camera finding its mark would tell it: here that is the world's own answer, a little off.
    """
    sight=lambda anchor_id:c.backend.locate(world.anchor(anchor_id).pose);rng=np.random.default_rng(seed);legs=[];c.set_assist(True)
    for index,anchor_id in enumerate(route or c.scene.route):
        survey=not c.scene.anchor(anchor_id).surveyed;look(c,world,rng,only=[anchor_id],again=True)
        press=(lambda anchor:Survey("operator",anchor)) if survey else (lambda anchor:Transfer("operator",anchor))
        leg=dock_by_hand(c,anchor_id,seed+index,sight=sight,press=press,**skill);legs.append({"anchor":anchor_id,"survey":survey,**leg})
        if not leg["docked"]:break
    return legs


def measurements(events):
    """What the handovers among some events measured: from which anchor to which, and the pose of the second in the frame of the first."""
    return [{"from":event["from_anchor"],"to":event["anchor_id"],"relative":np.asarray(event["relative_pose"],dtype=float),"survey":bool(event["survey"])} for event in events if event["kind"]=="anchor_measured"]


def _apart(measured,first,second):
    """How far the pose of one anchor seen from another is from what was measured: position over its spread, attitude over its spread."""
    off=inverse(measured) @ inverse(first) @ second
    return np.r_[off[:3,3]/SIGMA_M,rotation_vector(off[:3,:3])/SIGMA_RAD]


def adjust(datum,pose,edges):
    """Place the anchors where the measurements agree best, the datum where it is given.

    Returns the poses, by anchor; how far the measurements were from
    agreeing when the anchors were placed one after the other along the
    walk; and how far each measurement is from the poses settled on.
    """
    chained={datum:np.asarray(pose,dtype=float).copy()};closing=[]
    for edge in edges:
        if edge["from"] not in chained:raise ValueError(f"锚点 {edge['from']} 的测量接不到基准锚点上")
        reached=chained[edge["from"]] @ edge["relative"]
        if edge["to"] in chained:
            # Come back to an anchor already placed: the walk closes on itself here, and by this much it does not.
            apart,askew=pose_error(reached,chained[edge["to"]]);closing.append({"anchor":edge["to"],"from":edge["from"],"position_m":apart,"angle_rad":askew})
        else:chained[edge["to"]]=reached
    free=[anchor for anchor in chained if anchor!=datum]

    def placed(values):
        poses={datum:chained[datum]}
        for index,anchor in enumerate(free):
            step=values[6*index:6*index+6];poses[anchor]=chained[anchor] @ transform(Rotation.from_rotvec(step[3:]).as_matrix(),step[:3])
        return poses

    def unsettled(values):
        poses=placed(values);return np.concatenate([_apart(edge["relative"],poses[edge["from"]],poses[edge["to"]]) for edge in edges])

    solved=least_squares(unsettled,np.zeros(6*len(free)),x_scale=np.tile(np.r_[[SIGMA_M]*3,[SIGMA_RAD]*3],len(free))) if free else None
    poses=placed(solved.x if free else np.zeros(0));left=[]
    for edge in edges:
        apart,askew=pose_error(poses[edge["from"]] @ edge["relative"],poses[edge["to"]]);left.append({"from":edge["from"],"to":edge["to"],"position_m":apart,"angle_rad":askew})
    return {"poses":poses,"chained":chained,"closing":closing,"residuals":left}


def surprises(scene,edges):
    """How far each handover found its anchor from where a scene has it, seen from the anchor it was measured from. On a scene that is right these are small; one that grows says the scene wants surveying again."""
    rows=[]
    for edge in edges:
        apart,askew=pose_error(scene.anchor(edge["from"]).pose @ edge["relative"],scene.anchor(edge["to"]).pose)
        rows.append({"from":edge["from"],"anchor":edge["to"],"position_mm":round(apart*1000,4),"angle_deg":round(float(np.rad2deg(askew)),4)})
    return rows


def calibrated(drawing,poses,grid=None,config=None):
    """The drawing with its anchors where they were found to stand.

    Given what was learned of the space on the way round, the scene is a
    cautious one: what the range sensor met that the drawing does not have
    becomes an obstacle, all the space nobody looked at is closed to the
    robot, and until the robot has been run in it the clearance is doubled.
    """
    data=drawing.to_dict()
    for anchor in data["anchors"]:
        if anchor["id"] in poses:
            anchor["pose"]=np.asarray(poses[anchor["id"]],dtype=float).tolist();anchor.pop("surveyed",None)
    data.update(id=drawing.id.replace("_drawing","")+"_calibrated",name=drawing.name.replace("（图纸）","")+"（标定后）",description="锚点位姿来自手动走一圈的标定；未走到的锚点仍是图纸上的位姿")
    if grid is not None:
        placed=SceneSpec.from_dict(data);data["obstacles"]=data["obstacles"]+space.found(grid);data["unseen"]=space.unseen(grid,placed,config or RobotConfig())
        data["clearance_factor"]=FIRST_RUN_CLEARANCE;data["description"]+="；没有观测到的空间按障碍处理，首次运行间隙加倍"
    return SceneSpec.from_dict(data)


def vouched(scene):
    """A calibrated scene with the space nobody looked at open again: what it is once a person has looked and given their word that nothing stands there. The clearance stays as it was."""
    data=scene.to_dict();data.pop("unseen",None);data["description"]=data["description"].replace("没有观测到的空间按障碍处理","没有观测到的空间已由人确认放开")
    return SceneSpec.from_dict(data)


def drive(scene,world,route=None,sim_s=1800.,each=None):
    """Have the planner walk a route on a scene, in the world as it stands. Returns how it went, and how deep the robot was ever pressed into anything on the way.

    ``each`` is called with the controller after every stretch of simulation, for whoever is watching.
    """
    c=stand(scene,world);route=list(route or scene.route);deepest=[0.]

    def watch():
        deepest[0]=max(deepest[0],float(c.physics.penetration()))
        if each is not None:each(c)
    try:
        runner=Runner(c,make("walk",{"route":route}));runner.start()
        walked=runner.run(sim_s=sim_s,each=watch);failure=runner.failure
    except Refused as refusal:walked=False;failure=str(refusal)
    return {"walked_the_route":bool(walked and c.anchor_ids[c.support]==route[-1]),"handovers":sum(event["kind"]=="support_transferred" for event in c.events),"of":len(route),
            "sim_seconds":round(float(c.time),1),"failure":failure,"deepest_contact_m":deepest[0],"anchors_found_off_the_scene":surprises(scene,measurements(c.events))}


def compare(poses,world):
    """How far each anchor was placed from where it really stands. Only a simulation knows this."""
    rows={}
    for anchor,pose in poses.items():
        apart,askew=pose_error(np.asarray(pose,dtype=float),world.anchor(anchor).pose);rows[anchor]={"position_mm":round(apart*1000,4),"angle_deg":round(float(np.rad2deg(askew)),4)}
    return rows
