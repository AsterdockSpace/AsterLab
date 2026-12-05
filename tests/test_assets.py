import json
import shutil

import numpy as np
import pytest

from wormlab.assets import FILES,SCHEMA,asset_folders,load_asset,load_asset_scene,provenance,scene_from_asset
from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.scenarios import SceneSpec,load_scene
from wormlab.skills import Demonstrate,Runner
from wormlab.surfaces import ANCHOR_STAND_HEIGHT_M
from wormlab.tasks import load_task

SATELLITES=ROOT/"assets"/"satellites"
NAMES=("compute_large","geo_box","ir_scope","leo_flat")


def test_the_four_placeholder_spacecraft_are_data_that_says_what_it_is():
    # Those that come with the program; what this machine has brought in besides is not looked at here.
    built_in=[folder for folder in asset_folders() if folder.parent==SATELLITES]
    assert tuple(folder.name for folder in built_in)==NAMES
    for folder in built_in:
        asset=load_asset(folder);manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
        assert manifest["schema"]==SCHEMA and set(manifest["files"])==set(FILES) and "占位" in asset["note"]
        # Each of the four files stands on its own and says it is a placeholder, and where it comes from.
        said=provenance(asset);assert set(said)==set(FILES) and all(part["status"]=="placeholder" and part["source"] for part in said.values())
        assert all(part["type"] in ("box","cylinder") for part in asset["shape"]["parts"]) and asset["mass"]["mass_kg"]>0 and len(asset["mass"]["inertia_kg_m2"])==3
    assert {load_asset(folder)["class"] for folder in asset_folders() if folder.parent==SATELLITES}=={"internet_small","communications","infrared","computing_large"}


@pytest.mark.parametrize("name",NAMES)
def test_a_spacecraft_loads_as_a_scene_in_orbit_with_its_own_mass_properties(name):
    asset=load_asset(SATELLITES/name);scene=load_scene(SATELLITES/name)
    assert scene.id==name and len(scene.obstacles)==len(asset["shape"]["parts"]) and len(scene.anchors)==len(asset["interfaces"]["anchors"])
    assert load_scene(SATELLITES/name/"manifest.json").to_dict()==scene.to_dict()==SceneSpec.from_dict(scene.to_dict()).to_dict()
    # Every anchor stands off the surface point it was given at, along the normal given.
    for item,anchor in zip(asset["interfaces"]["anchors"],scene.anchors):
        normal=np.asarray(item["normal"],dtype=float)/np.linalg.norm(item["normal"])
        np.testing.assert_allclose(anchor.pose[:3,2],normal,atol=1e-9);np.testing.assert_allclose(anchor.pose[:3,3],np.asarray(item["surface_point"])+ANCHOR_STAND_HEIGHT_M*normal,atol=1e-9)
    c=Controller(scene=scene);host=c.physics.host_body;model=c.physics.model
    assert c.environment["microgravity"] and c.environment["floating_base"] and c.environment["host_mass_kg"]==asset["mass"]["mass_kg"]
    assert model.body_mass[host]==asset["mass"]["mass_kg"];np.testing.assert_allclose(sorted(model.body_inertia[host]),sorted(asset["mass"]["inertia_kg_m2"]),rtol=1e-6)
    assert scene.host["provenance"]["mass"]["status"]=="placeholder" and c.phase=="IDLE" and c._checker().valid(c.backend.q)
    # A heavier host of the same shape: the inertia goes with the mass.
    c.set_environment(host_mass_kg=2*asset["mass"]["mass_kg"]);np.testing.assert_allclose(sorted(model.body_inertia[host]),sorted(2*np.asarray(asset["mass"]["inertia_kg_m2"])),rtol=1e-6)
    # Held still on the ground instead, if asked.
    held=Controller(scene=scene,environment={"floating_base":False});assert not held.environment["floating_base"] and held.environment["microgravity"]


def test_the_robot_walks_round_a_spacecraft_that_floats_free_and_turns_it_a_little():
    c=Controller(scene=load_scene(SATELLITES/"leo_flat"));skill=Demonstrate(loop=False);runner=Runner(c,skill);runner.start()
    assert runner.run() and skill.cycles==1 and len(runner.completed_legs)==len(c.scene.route),runner.failure
    turned=np.rad2deg(np.linalg.norm(c.host_offset()));assert .05<turned<3 and not [e for e in c.events if e["kind"]=="hold"]
    assert c.anchor_ids[c.support]=="a1" and c.snapshot()["environment"]["floating_base"] is True


def test_replacing_a_file_of_an_asset_changes_what_loads_and_nothing_else(tmp_path):
    folder=tmp_path/"leo_flat";shutil.copytree(SATELLITES/"leo_flat",folder);before=load_scene(folder)
    # Measured mass properties in the place of the placeholder.
    mass=json.loads((folder/"mass.json").read_text(encoding="utf-8"));mass.update(status="measured",source="质量特性测试报告（示例）",mass_kg=312.5,inertia_kg_m2=[41.,160.,198.],com_m=[.02,0,-.1])
    (folder/"mass.json").write_text(json.dumps(mass,ensure_ascii=False),encoding="utf-8")
    after=load_scene(folder);c=Controller(scene=after);host=c.physics.host_body
    assert after.host["mass_kg"]==312.5 and after.host["provenance"]["mass"]=={"status":"measured","source":"质量特性测试报告（示例）"} and after.host["provenance"]["shape"]["status"]=="placeholder"
    assert c.physics.model.body_mass[host]==312.5 and after.to_dict()["anchors"]==before.to_dict()["anchors"] and after.obstacles==before.obstacles
    # Another shape: one more part, nothing else touched.
    shape=json.loads((folder/"shape.json").read_text(encoding="utf-8"));shape["parts"].append({"name":"star_tracker","type":"cylinder","size":[.05,.08],"position":[-1.1,.5,.08]})
    (folder/"shape.json").write_text(json.dumps(shape,ensure_ascii=False),encoding="utf-8")
    again=load_scene(folder);assert len(again.obstacles)==len(before.obstacles)+1 and again.host==after.host
    assert "star_tracker" in [again_part["name"] for again_part in again.obstacles] and Controller(scene=again).phase=="IDLE"
    # What an asset must say is checked: a file that does not say what it is, is refused.
    (folder/"moving.json").write_text(json.dumps({"wings":[],"objects":[]}),encoding="utf-8")
    with pytest.raises(ValueError,match="status"):load_scene(folder)
    unreachable=load_asset(SATELLITES/"leo_flat");unreachable["interfaces"]["anchors"][1]["surface_point"]=[5.,0,0]
    with pytest.raises(ValueError,match="找不到起始姿态"):scene_from_asset(unreachable)


def test_a_task_of_several_skills_runs_on_the_flat_spacecraft():
    # The flap is made to stick: the asset itself comes without faults.
    scene=SceneSpec.from_dict({**load_scene(SATELLITES/"leo_flat").to_dict(),"faults":[{"kind":"wing_stuck","wing":"w1","at_deg":35,"torque_nm":.6}]})
    c=Controller(scene=scene);task=load_task(ROOT/"tasks"/"卫星上展开副翼.json");runner=Runner(c,task);runner.start()
    assert runner.run() and [o["outcome"] for o in task.outcomes]==["done","done","skipped","done","done","done"],runner.failure
    assert c.wing_status("w1")["latched"] and [e["assisted"] for e in c.events if e["kind"]=="wing_deployed"]==[True]
    assert len([e for e in c.events if e["kind"]=="observed"])==1 and c.tools=={"A":None,"B":None} and c.anchor_ids[c.support]=="a1"
    assert not [e for e in c.events if e["kind"]=="hold"] and c.environment["floating_base"]
