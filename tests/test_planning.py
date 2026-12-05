import numpy as np
import pytest

from wormlab.config import RobotConfig
from wormlab.planning import CORNER_BLEND_S,DWELL_S,Trajectory,plan,rrt_connect
from wormlab.scene import CollisionChecker
from wormlab.kinematics import Kinematics,transform
from wormlab.scenarios import legacy_scene

COLLISIONS={
 "obstacle":[-.3192091129,-1.9797736022,1.9175201919,-1.5662019581,1.1840013184,-1.1060035076,.3304167527],
 "ground":[-.4934201204,-1.0769022268,-.4754245435,1.8913695874,-.4249946181,-.4234488118,-1.0783469957],
 "self":[.9950127479,-.7436055922,.6829580366,2.9385670194,-.2698788390,1.6919647920,-.2021068770]
}


@pytest.mark.parametrize("kind",["obstacle","ground","self"])
def test_collision_categories(kind):
    checker=CollisionChecker(RobotConfig())
    result=checker.check(COLLISIONS[kind])
    assert not result.valid
    if kind!="self":
        assert any(kind in p[:2] for p in result.pairs)
    else:
        assert any(p[0].startswith("link") and p[1].startswith("link") for p in result.pairs)


def test_limits_and_nonfinite_are_rejected():
    checker=CollisionChecker(RobotConfig())
    assert not checker.valid(np.full(7,99.))
    assert not checker.valid(np.full(7,np.nan))
    assert not checker.valid([1,2])


def test_rrt_finds_path_when_direct_interpolation_collides():
    c=RobotConfig();checker=CollisionChecker(c)
    start=np.array([-1.380345047,-1.321023663,1.789334278,.140229718,.524679969,.227572070,.528242051])
    goal=np.array([.702416058,-.871949367,.981262372,.804812448,-1.209909650,.363480836,2.064526650])
    assert checker.valid(start) and checker.valid(goal)
    assert not checker.edge(start,goal)
    path=rrt_connect(start,goal,checker,c.limits,seed=4)
    assert path is not None and len(path)>2
    np.testing.assert_allclose(path[0],start)
    np.testing.assert_allclose(path[-1],goal)
    assert all(checker.edge(a,b) for a,b in zip(path[:-1],path[1:]))


def test_trajectory_obeys_velocity_acceleration_and_continuity():
    c=RobotConfig()
    path=np.array([c.home,c.home+np.linspace(-.5,.5,7),c.home+.15])
    trajectory=Trajectory.build(path,c.vmax,c.amax)
    times=np.linspace(0,trajectory.duration,10001)
    velocity=np.array([trajectory.sample(t)[1] for t in times])
    acceleration=np.diff(velocity,axis=0)/np.diff(times)[:,None]
    assert np.max(np.abs(velocity))<=c.vmax*1.00001
    # Within a segment the acceleration limit holds; the one sharp corner is
    # crossed slowly enough that the jump there is what the limit allows.
    corner=int(np.searchsorted(times,trajectory.starts[1]))
    smooth=np.delete(acceleration,[corner-1,corner],axis=0)
    assert np.max(np.abs(smooth))<=c.amax*1.001
    jump=trajectory.sample(trajectory.starts[1]+1e-9)[1]-trajectory.sample(trajectory.starts[1]-1e-9)[1]
    assert np.max(np.abs(jump))<=c.amax*CORNER_BLEND_S*1.001
    for t in (trajectory.starts[0],trajectory.starts[-1]):
        assert np.linalg.norm(trajectory.sample(t)[1])<1e-10
    for t,point in zip(trajectory.starts,path):
        np.testing.assert_allclose(trajectory.sample(t)[0],point,atol=1e-12)
    np.testing.assert_allclose(trajectory.sample(trajectory.duration+1)[0],path[-1])


def test_trajectory_runs_through_collinear_waypoints_and_stops_at_a_repeated_one():
    c=RobotConfig();step=np.linspace(.02,.05,7)
    path=np.array([c.home+step*k for k in (0,1,2,3,3,4,5)])
    trajectory=Trajectory.build(path,c.vmax,c.amax)
    # Straight through the first two waypoints, at rest for the dwell, then on.
    assert trajectory.speeds[1]>0 and trajectory.speeds[2]>0
    assert trajectory.speeds[3]==trajectory.speeds[4]==0 and trajectory.durations[3]==DWELL_S
    for t in np.linspace(trajectory.starts[3],trajectory.starts[4],5):
        position,velocity=trajectory.sample(t)
        np.testing.assert_allclose(position,path[3]);assert not velocity.any()
    stop_and_go=sum(Trajectory.build(path[i:i+2],c.vmax,c.amax).duration for i in (0,1,2,4,5))+DWELL_S
    assert trajectory.duration<stop_and_go


def test_planning_refuses_colliding_start():
    c=RobotConfig()
    result=plan(c,np.asarray(COLLISIONS["ground"]),transform(position=[0,0,.8]),"A",transform(position=c["root_position_m"]))
    assert not result.success and result.trajectory is None

def test_segment_through_a_thin_plate_is_rejected_although_both_ends_are_clear():
    config=RobotConfig();scene=legacy_scene(config);anchor=transform(position=config["root_position_m"])
    start=config.home.copy();goal=start.copy();goal[0]+=np.deg2rad(14)
    kin=Kinematics(config);a=kin.free_pose(start,"A",anchor)[:3,3];b=kin.free_pose(goal,"A",anchor)[:3,3]
    # A 1 mm plate across the path of the free end, halfway through the swing.
    heading=float(np.rad2deg(np.arctan2(b[1]-a[1],b[0]-a[0])))
    scene.obstacles.append({"name":"plate","type":"box","position":((a+b)/2).tolist(),"size":[.0005,.03,.03],"rotation_deg":[0,0,heading]})
    checker=CollisionChecker(config,"A",anchor,scene)
    assert checker.valid(start) and checker.valid(goal)
    assert not checker.edge(start,goal)
    path=rrt_connect(start,goal,checker,config.limits,seed=3)
    assert path is not None and len(path)>2
    assert all(checker.edge(p,q) for p,q in zip(path[:-1],path[1:]))


def test_clearance_is_one_rule_for_every_segment():
    config=RobotConfig();checker=CollisionChecker(config)
    q=np.asarray(COLLISIONS["ground"]);spare,pair=checker.spare(q)
    assert spare<0 and not checker.valid(q)
    assert checker.clearance_m==config["motion_clearance_m"]>0


def test_anchors_are_obstacles_except_to_an_end_on_their_own_axis():
    from wormlab.config import ROOT
    from wormlab.controller import Controller
    from wormlab.scenarios import load_scene
    c=Controller(scene=load_scene(ROOT/"scenes"/"benches"/"ground_rectangle.json"))
    checker=CollisionChecker(c.config,c.support,c.anchor,c.scene);kin=c.physics.kin
    station=next(a for a in c.scene.anchors if a.id!=c.anchor_ids[c.support] and np.linalg.norm(a.pose[:3,3]-c.anchor[:3,3])<.6)
    mate=station.mate(c.free_end)
    def at(offset):
        pose=mate.copy();pose[:3,3]+=offset
        ik=kin.solve(pose,c.physics.q,c.support,c.anchor);assert ik.success
        return checker.check(ik.q)
    # Seated, and anywhere on the straight line in or out, the end may be at the anchor.
    assert checker.check(c.physics.q).valid
    for height in (0,.02,.08):assert at(station.pose[:3,2]*height).valid
    # Beside the axis the socket is in the way, and so are the legs under it.
    side=station.pose[:3,0]
    for offset in (side*.03,side*.03+station.pose[:3,2]*.01,-station.pose[:3,2]*.06,side*.037-station.pose[:3,2]*.06):
        result=at(offset);assert not result.valid and "socket_" in result.reason,result.reason


def test_partially_withdrawn_end_in_corridor_withdraws_before_transit(tmp_path):
    from wormlab import demonstrations
    c,view,target,_,_=demonstrations.prepare(10053,tmp_path/"s10053",base="09_cylinder",support="B")
    try:
        station=c.scene.anchor(target);seat=station.mate(c.free_end)
        entry=seat.copy();entry[:3,3]+=.12*station.pose[:3,2]
        result=c.plan_target(entry,onward=seat)
        assert result.success,result.message
        assert "沿旧锚点法线退出" in result.method and result.elapsed_s<15.
    finally:
        view.close()
