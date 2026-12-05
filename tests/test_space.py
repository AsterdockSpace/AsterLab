"""What is known of the space round a bench, and keeping the robot out of the rest."""
import numpy as np

from wormlab import calibration,space
from wormlab.config import ROOT,RobotConfig
from wormlab.scenarios import SceneSpec,load_scene
from wormlab.scene import CollisionChecker,Physics


def test_the_body_and_the_readings_say_what_is_empty():
    grid=space.Space([0,0,0],[1,1,1],.05,passes=2)
    assert grid.shape==(20,20,20) and not grid.empty().any()
    # Where the body is, and within reach of it, was empty; farther off nothing is known.
    grid.sweep([[.2,.5,.5],[.6,.5,.5]],.08);centres=grid.centres()
    off=np.linalg.norm(centres[...,1:]-.5,axis=-1);along=centres[...,0]
    assert grid.swept[(off<=.07)&(along>=.2)&(along<=.6)].all() and not grid.swept[off>.13].any() and not grid.swept[along>.75].any()
    # One look through a cell is not enough; a second from elsewhere is. What is looked through stops short of where the reading ended.
    grid.look([.5,.5,.05],[[.5,.5,.95]],.1);assert (grid.passes>=1).sum()>10 and not (grid.empty()&~grid.swept).any()
    grid.look([.52,.5,.05],[[.52,.5,.95]],.1);seen=grid.empty()&~grid.swept
    assert seen.any() and centres[seen][:,2].max()<.86 and np.abs(centres[seen][:,0]-.525).max()<.03
    # Where a reading ended on something new, something stands, whatever passed through.
    grid.strike([[.52,.52,.32]]);assert not grid.empty()[10,10,6] and grid.struck.sum()==1
    # Points outside the grid are nobody's business.
    grid.strike([[5,5,5]]);grid.look([.5,.5,.5],[[3,.5,.5]],.1);grid.sweep([[2,2,2],[3,3,3]],.05)


def test_boxes_cover_just_the_cells_they_were_made_from():
    rng=np.random.default_rng(3);grid=space.Space([-.3,0,.1],[.3,.4,.5],.05);cells=rng.random(grid.shape)<.6
    boxes=grid.boxes(cells);covered=np.zeros(grid.shape,dtype=int);centres=grid.centres()
    for centre,half in boxes:covered+=(np.abs(centres-centre)<half).all(axis=-1)
    assert ((covered==1)==cells).all() and covered.max()==1 and len(boxes)<cells.sum()


def test_what_the_scene_has_is_told_from_what_is_new():
    from wormlab.surfaces import surface_layout
    scene=load_scene(ROOT/"scenes"/"benches"/"wall_rectangle.json");seat=scene.anchor("v1").pose;wall=surface_layout(scene)["wall"]
    centre=np.asarray(wall["position"]);face=centre+[-wall["size"][0],.1,.2]
    on=[face,seat[:3,3],seat[:3,3]-.1*seat[:3,2]];new=[face+[-.2,0,0],seat[:3,3]+.2*seat[:3,2],[-.4,0,.8]]
    assert space.known(scene,on,.03).all() and not space.known(scene,new,.03).any()
    # An anchor known only from a drawing is also where it has been seen to stand.
    moved=seat.copy();moved[:3,3]+=[-.1,.12,0]
    assert not space.known(scene,[moved[:3,3]],.03)[0] and space.known(scene,[moved[:3,3]],.03,{"v1":moved})[0]
    # Deep inside the wall counts as inside it; on its face does not.
    assert space.known(scene,[centre],-.02)[0] and not space.known(scene,[face],-.02)[0]


def _with_unseen(boxes):
    data=load_scene(ROOT/"scenes"/"benches"/"ground_rectangle.json").to_dict();data["unseen"]=boxes
    return SceneSpec.from_dict(data)


def test_unseen_space_is_kept_clear_of_like_any_obstacle():
    config=RobotConfig();plain=_with_unseen([]);q=np.deg2rad(plain.initial_q_deg);anchor=plain.anchor(plain.start_anchor).pose
    free=CollisionChecker(config,"A",anchor,plain);assert free.check(q).valid
    tip=Physics(config,plain).kin.free_pose(q,"A",anchor)[:3,3]
    # A box of unseen space the free end stands in, among many that are far off.
    far=[[3+.1*i,3,3,.04,.04,.04] for i in range(400)]
    scene=_with_unseen(far+[[*tip,.03,.03,.03]]);checker=CollisionChecker(config,"A",anchor,scene);refused=checker.check(q)
    assert not refused.valid and "未观测空间" in refused.reason and any("unseen_400" in pair for pair in refused.pairs)
    # Under a slab of it, with the clearance to spare, the robot may stand; nearer than the clearance it may not.
    room=config["motion_clearance_m"];slab=lambda bottom:CollisionChecker(config,"A",anchor,_with_unseen([[tip[0],tip[1],bottom+.1,.6,.6,.1]]))
    bottom=tip[2]+.5;worst=None
    while worst is None:bottom-=.03;_,worst=slab(bottom).spare(q)
    top=bottom-worst[2];spare,worst=slab(top+room+.004).spare(q)
    assert abs(spare-.004)<1e-4
    assert slab(top+room+.004).check(q).valid and not slab(top+room-.003).check(q).valid
    # A move that would pass through it is refused along the way, though it starts and ends clear.
    swung=q.copy();swung[0]+=np.deg2rad(40);there=Physics(config,plain).kin.free_pose(swung,"A",anchor)[:3,3];across=int(np.argmax(np.abs(there-tip)))
    half=np.full(3,.25);half[across]=.02;middle=(tip+there)/2;middle[2]=.32;wall=CollisionChecker(config,"A",anchor,_with_unseen([[*middle,*half]]))
    assert np.abs(there-tip)[across]>.15 and wall.valid(q) and wall.valid(swung) and free.edge(q,swung) and not wall.edge(q,swung)
    # The same boxes go with the checker when the other end takes over the support.
    assert not checker.with_support("A",anchor).check(q).valid
    # They are for clearance only: nothing is drawn for them and nothing in the simulation runs into them.
    names=lambda model:[model.geom(i).name for i in range(model.ngeom)]
    assert not any(name.startswith("unseen_") for name in names(Physics(config,scene).model)) and "unseen_400" in names(checker.physics.model)
    # A scene keeps them when written and read again, and says nothing of them when it has none.
    assert SceneSpec.from_dict(scene.to_dict()).unseen==scene.unseen and "unseen" not in plain.to_dict()


def test_the_range_sensor_reads_what_the_end_looks_at():
    drawing,world,_=calibration.bench(seed=0);c=calibration.stand(drawing,world);reading=c.backend.ranges(c.free_end)
    count=np.prod(c.config.raw["range_sensor"]["rays"]);assert reading["directions"].shape==(count,3) and reading["range_m"].shape==(count,)
    # The free end looks down at the bench: the readings end on the ground or on an anchor, none on the robot itself.
    eye=reading["pose"];ended=np.isfinite(reading["range_m"]);points=eye[:3,3]+(reading["directions"] @ eye[:3,:3].T)[ended]*reading["range_m"][ended,None]
    assert ended.sum()>count/2 and not reading["own"].any() and space.known(world,points,.01).all()
    # The sensor in the end that is docked sees its own anchor, close up.
    assert np.nanmin(c.backend.ranges(c.support)["range_m"])<.06
    # Without a sensor in the configuration there is no reading.
    del c.config.raw["range_sensor"];assert c.backend.ranges(c.free_end) is None
