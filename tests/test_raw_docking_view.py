import mujoco
import numpy as np
import pytest

from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.rendering import View
from wormlab.scenarios import load_scene
from wormlab.recording import Recorder,validate_episode,export_npz


@pytest.mark.parametrize("end",["A","B"])
def test_all_three_docking_features_are_actually_visible_at_contact(end):
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"));index=0 if end=="A" else 1
    if end=="B":
        result=c.plan_target(c.scene.anchor("g1").mate("B"));assert result.success
        c.physics.place(result.ik.q,"A",c.anchor)
    view=View(c.physics,320,240)
    try:
        rgb=view.render_first_person(end)
        seg=view.first_person_segmentation(end)
        for marker in range(3):
            gid=c.physics.model.geom(f"dock_feature_{index}_{marker}").id
            assert np.count_nonzero((seg[:,:,0]==gid)&(seg[:,:,1]==mujoco.mjtObj.mjOBJ_GEOM))>=3
        assert rgb.std()>10 and view.eye_status[end]["frame_valid"]
    finally:view.close()


def test_geometry_warning_never_replaces_or_masks_renderer_pixels(monkeypatch):
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"));view=View(c.physics,320,240)
    try:
        monkeypatch.setattr("wormlab.rendering.blocked_geometry",lambda *a,**kw:["forced_model_overlap"])
        rgb=view.render_first_person("B");direct=view._pixels(view._eye_scene,480,320)
        np.testing.assert_array_equal(rgb,direct)
        status=view.first_person_calibration("B")
        assert status["geometry_overlap"] and status["frame_valid"] and not status["image_replaced"]
    finally:view.close()


def test_new_recordings_preserve_every_raw_image_even_with_geometry_warning(tmp_path,monkeypatch):
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"));view=View(c.physics,320,240)
    recorder=Recorder(c.config,output=tmp_path/"raw")
    try:
        monkeypatch.setattr("wormlab.rendering.blocked_geometry",lambda *a,**kw:["model_overlap"])
        for _ in range(2):
            c.step(25);rgb=view.render_first_person(c.free_end)
            recorder.capture(c.snapshot(),view.render(),view.calibration(),rgb,view.first_person_calibration(c.free_end))
        path=recorder.close();result=validate_episode(path)
        assert result["success"] and result["raw_first_person_images"]==2
        assert result["valid_first_person_images"]==2 and result["occluded_first_person_images"]==0
        assert result["replaced_first_person_images"]==0 and result["geometry_warning_images"]==2
        data=np.load(export_npz(path))
        assert data["first_person_valid"].all() and not data["first_person_image_replaced"].any()
    finally:view.close()
