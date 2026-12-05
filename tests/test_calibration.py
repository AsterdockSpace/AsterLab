"""The bench whose anchors stand off the drawing, surveying an anchor by a handover, and placing the anchors where the measurements agree."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wormlab import calibration,space
from wormlab.config import ROOT
from wormlab.intent import EndPose,Refused,Survey,Transfer
from wormlab.kinematics import inverse,pose_error,transform
from wormlab.scene import CollisionChecker
from wormlab.scenarios import SceneSpec,load_scene
from wormlab.skills import Runner,make


def test_a_bench_is_the_drawing_with_every_anchor_but_the_first_moved_a_known_way():
    drawing,world,off=calibration.bench(seed=4);again=calibration.bench(seed=4)[1];base=load_scene(ROOT/"scenes"/"benches"/"ground_rectangle.json")
    assert [a.id for a in drawing.anchors]==[a.id for a in world.anchors]==[a.id for a in base.anchors] and set(off)=={a.id for a in base.anchors}-{base.start_anchor}
    for anchor in base.anchors:
        apart,askew=pose_error(world.anchor(anchor.id).pose,anchor.pose);same=anchor.id==base.start_anchor
        assert np.allclose(drawing.anchor(anchor.id).pose,anchor.pose) and drawing.anchor(anchor.id).surveyed==same and world.anchor(anchor.id).surveyed
        assert (apart==0 and askew==0) if same else (1e-4<apart<.02 and askew<np.deg2rad(4.2)) and np.allclose(world.anchor(anchor.id).pose,again.anchor(anchor.id).pose)
    # Whether an anchor is surveyed is kept through a scene file, and is not written where it goes without saying.
    assert not SceneSpec.from_dict(drawing.to_dict()).anchor("r3").surveyed and all("surveyed" not in a for a in base.to_dict()["anchors"])


def test_nothing_docks_by_itself_to_an_anchor_known_only_from_a_drawing():
    drawing,world,_=calibration.bench(seed=0);c=calibration.stand(drawing,world)
    for skill in (make("dock",{"anchor":"r1"}),make("walk",{"route":["r1","r2"]}),make("follow_policy",{"policy":"local:servo","anchor":"r1","privileged":True})):
        with pytest.raises(Refused,match="尚未标定"):Runner(c,skill).start()
    said=c.submit(Transfer("panel","r1"));assert not said and said.refused and "尚未标定" in said.reason
    # Nor is a survey taken with the end nowhere near where the anchor is drawn, or of an anchor that is surveyed, or a sighting far off the drawing.
    far=c.submit(Survey("panel","r1"));assert not far and "超出标定范围" in far.reason
    known=c.submit(Survey("panel","r0"));assert not known and known.refused
    with pytest.raises(Refused):c.anchor_seen("r1",drawing.anchor("r1").pose @ transform(position=[.05,0,0]))
    with pytest.raises(Refused):c.anchor_seen("r0",drawing.anchor("r0").pose)
    assert c.phase=="IDLE" and not c.sightings and c.bad_anchors==set()


def test_a_lock_closed_where_no_anchor_stands_finds_nothing_and_the_anchor_is_not_blamed():
    drawing,world,_=calibration.bench(seed=0);c=calibration.stand(drawing,world)
    # Brought to where the drawing has the anchor, a little above it: within the survey range, but the real seat is elsewhere.
    c.submit(EndPose("test",drawing.anchor("r1").mate("B") @ transform(position=[0,0,-.012]))).require()
    while c.phase=="JOGGING" and c.time<60:c.step(50)
    c.step(400);assert c.submit(Survey("test","r1"))
    while c.phase=="TRANSFER":c.step(50)
    assert c.phase=="HELD" and "夹紧失败" in c.message and c.support=="A" and not c.scene.anchor("r1").surveyed and c.bad_anchors==set() and c.surveying is None
    assert any(event["kind"]=="clamp_failed" for event in c.events) and not any(event["kind"]=="anchor_surveyed" for event in c.events)


@pytest.fixture(scope="module")
def walked():
    drawing,world,off=calibration.bench(seed=0);c=calibration.stand(drawing,world)
    return drawing,world,c,calibration.walk_by_hand(c,world,["r1","r2"],seed=0)


def test_a_handover_by_hand_finds_where_the_anchor_really_stands(walked):
    drawing,world,c,legs=walked
    assert [leg["docked"] for leg in legs]==[True,True] and all(leg["survey"] for leg in legs) and c.support=="A" and c.anchor_ids["A"]=="r2"
    for anchor in ("r1","r2"):
        drawn=pose_error(drawing.anchor(anchor).pose,world.anchor(anchor).pose);found=pose_error(c.scene.anchor(anchor).pose,world.anchor(anchor).pose)
        assert c.scene.anchor(anchor).surveyed and drawn[0]>.005 and found[0]<.0006 and found[1]<np.deg2rad(.08)
    assert not c.scene.anchor("r3").surveyed and not c.sightings
    kinds=[event["kind"] for event in c.events];assert kinds.count("anchor_surveyed")==2 and kinds.count("anchor_measured")==2 and kinds.count("anchor_sighted")==2 and kinds.count("support_transferred")==2
    # The robot reports itself from where its support is taken to be held: to the controller the support stands exactly on its anchor.
    assert pose_error(c.backend.tcp(c.support),c.anchor)[0]<1e-9 and c.backend.source=="simulation:bench"


def test_the_measurements_place_the_anchors_and_the_planner_walks_on_the_result(walked,tmp_path):
    drawing,world,c,_=walked;edges=calibration.measurements(c.events)
    assert [(edge["from"],edge["to"],edge["survey"]) for edge in edges]==[("r0","r1",True),("r1","r2",True)]
    found=calibration.adjust("r0",drawing.anchor("r0").pose,edges);scene=calibration.calibrated(drawing,found["poses"]);scene.save(tmp_path/"scene.json")
    assert not found["closing"] and all(row["position_m"]<1e-9 for row in found["residuals"]) and max(row["position_mm"] for row in calibration.compare(found["poses"],world).values())<.6
    scene=load_scene(tmp_path/"scene.json");assert [a.surveyed for a in scene.anchors]==[True,True,True,False,False,False]
    again=calibration.stand(scene,world);runner=Runner(again,make("walk",{"route":["r1","r2"]}));runner.start()
    assert runner.run(sim_s=600.) and again.anchor_ids[again.support]=="r2" and again.physics.penetration()<1e-4
    # Each handover found its anchor where the calibrated scene has it, to well within what a lock takes in.
    met=calibration.surprises(scene,calibration.measurements(again.events));assert len(met)==2 and max(row["position_mm"] for row in met)<1. and max(row["angle_deg"] for row in met)<.2
    # On the drawing the same walk would have been refused; and beyond what was surveyed it still is.
    with pytest.raises(Refused,match="尚未标定"):Runner(again,make("dock",{"anchor":"r3"})).start()


def test_a_handover_that_finds_its_anchor_off_the_scene_says_the_scene_wants_surveying_again(walked):
    drawing,world,c,_=walked;scene=calibration.calibrated(drawing,calibration.adjust("r0",drawing.anchor("r0").pose,calibration.measurements(c.events))["poses"])
    # The bench as it was calibrated: nothing to say. Then one anchor is moved a little, less than a lock takes in, and docked to again.
    moved=world.to_dict();moved["anchors"][1]["pose"]=(world.anchor("r1").pose @ transform(position=[.0019,0,0])).tolist();moved=SceneSpec.from_dict(moved)
    for bench,expected in ((world,False),(moved,True)):
        again=calibration.stand(scene,bench);runner=Runner(again,make("dock",{"anchor":"r1"}));runner.start()
        assert runner.run(sim_s=300.) and again.anchor_ids[again.support]=="r1"
        said=[event for event in again.events if event["kind"]=="anchor_off_scene"]
        assert bool(said)==expected and bool(again.anchors_off)==expected
        if expected:assert said[0]["anchor_id"]=="r1" and .0015<said[0]["position_m"]<.0025 and again.anchors_off["r1"]["position_m"]==said[0]["position_m"]


@pytest.fixture(scope="module")
def watched():
    """The same two legs by hand on a bench with a beam nobody drew, what is learned of the space kept on the way, and where the robot stood each time it was noted."""
    drawing,world,_=calibration.bench(seed=0,beam=True);c=calibration.stand(drawing,world);grid=space.around(drawing,c.config);c.watch_space(grid);stood=[];note=c._note_space

    def keep():
        note();stood.append((c.backend.q.copy(),c.support,c.anchor.copy()))
    c._note_space=keep;legs=calibration.walk_by_hand(c,world,["r1","r2"],seed=0);assert all(leg["docked"] for leg in legs)
    found=calibration.adjust("r0",drawing.anchor("r0").pose,calibration.measurements(c.events))
    return drawing,world,c,grid,calibration.calibrated(drawing,found["poses"],grid,c.config),stood


def test_space_nobody_looked_at_is_closed_in_the_calibrated_scene(watched,tmp_path):
    drawing,world,c,grid,scene,stood=watched
    # Standing still is not noted again; moving is, and each time the body and the readings say what was empty.
    assert 100<len(stood)<c.time/c.SPACE_PERIOD_S and grid.swept.sum()>1000 and (grid.passes>=grid.needed).sum()>1000 and (grid.empty()&~grid.swept).any()
    # The drawing is as it was; the calibrated scene is a cautious one, and stays so when written and read.
    assert not drawing.unseen and drawing.clearance_factor==1 and len(scene.unseen)>100 and scene.clearance_factor==calibration.FIRST_RUN_CLEARANCE
    scene.save(tmp_path/"scene.json");grid.save(tmp_path/"space.npz");again=load_scene(tmp_path/"scene.json");kept=space.Space.load(tmp_path/"space.npz")
    assert again.unseen==scene.unseen and again.clearance_factor==2 and (kept.empty()==grid.empty()).all() and kept.shape==grid.shape
    # The beam nobody drew hangs where nobody looked: no part of it is in space taken for empty, and all of it is closed.
    beam=next(item for item in world.obstacles if item["name"]=="beam");assert not any(item["name"]=="beam" for item in drawing.obstacles)
    inside=np.asarray(beam["position"])+np.asarray(beam["size"])*np.array([[x,y,z] for x in (-1,0,1) for y in np.linspace(-1,1,21) for z in (-1,0,1)])
    boxes=np.asarray(scene.unseen);closed=lambda point:bool((np.abs(point-boxes[:,:3])<=boxes[:,3:]+1e-9).all(axis=1).any())
    assert not grid.open_at(inside).any() and all(closed(point) for point in inside)
    # Where the hand took the robot stays open, with the doubled clearance: nowhere it stood is it too near to closed space.
    checkers={}
    for q,support,anchor in stood[::7]:
        checker=checkers.setdefault(support,CollisionChecker(c.config,support,anchor,scene)).with_support(support,anchor);checker.spare(q)
        pairs,distance,spare=checker._measured(checker.clearance_m);name=lambda geom:checker.physics.model.geom(int(geom)).name
        assert not [(name(a),name(b),d) for (a,b),d,s in zip(pairs,distance,spare) if s<0 and name(b).startswith("unseen_")]
    assert checker.clearance_m==2*c.config["motion_clearance_m"]
    # Vouched for by a person, the same scene has that space open again; the clearance stays doubled.
    opened=calibration.vouched(scene);assert not opened.unseen and opened.clearance_factor==2 and [a.pose.tolist() for a in opened.anchors]==[a.pose.tolist() for a in scene.anchors] and scene.unseen


def test_the_planner_walks_the_cautious_scene_inside_what_was_looked_at(watched):
    drawing,world,c,grid,scene,stood=watched;line=[]
    went=calibration.drive(scene,world,["r1","r2"],sim_s=900.,each=lambda robot:line.append(robot.physics.kin.world(robot.backend.q,robot.support,robot.anchor).points))
    assert went["walked_the_route"] and went["handovers"]==2 and went["deepest_contact_m"]==0 and went["failure"] is None
    # All the way the line through its joints lay in space known to be empty.
    assert len(line)>200 and grid.open_at(np.concatenate(line)).all()


def test_anchors_round_a_loop_are_placed_where_the_measurements_agree_best():
    rng=np.random.default_rng(3);ring=[transform(Rotation.from_euler("z",60*i,degrees=True).as_matrix(),[.5*np.cos(np.deg2rad(60*i)),.5*np.sin(np.deg2rad(60*i)),.1]) for i in range(6)];names=[f"a{i}" for i in range(6)]
    def edges(noise_m,noise_rad):
        made=[]
        for i in range(6):
            j=(i+1)%6;off=transform(Rotation.from_rotvec(rng.normal(0,noise_rad,3)).as_matrix(),rng.normal(0,noise_m,3))
            made.append({"from":names[i],"to":names[j],"relative":inverse(ring[i]) @ ring[j] @ off,"survey":j!=0})
        return made
    exact=calibration.adjust("a0",ring[0],edges(0.,0.))
    assert all(pose_error(exact["poses"][name],pose)[0]<1e-9 for name,pose in zip(names,ring)) and exact["closing"][0]["position_m"]<1e-9 and exact["closing"][0]["anchor"]=="a0"
    worse=better=0
    for _ in range(20):
        found=calibration.adjust("a0",ring[0],edges(.0005,np.deg2rad(.05)))
        chained=np.mean([pose_error(found["chained"][name],pose)[0] for name,pose in zip(names,ring)]);settled=np.mean([pose_error(found["poses"][name],pose)[0] for name,pose in zip(names,ring)])
        better+=settled<chained;worse+=settled>chained
        assert found["closing"][0]["position_m"]>0 and max(row["position_m"] for row in found["residuals"])<found["closing"][0]["position_m"]+1e-12
    assert better>=15
    with pytest.raises(ValueError):calibration.adjust("a0",ring[0],[{"from":"a3","to":"a4","relative":np.eye(4),"survey":True}])
