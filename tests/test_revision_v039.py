import numpy as np
import pytest
from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.rendering import View
from wormlab.scenarios import load_scene


def test_follow_defaults_closer_and_wheel_distance_survives_motion_resize_and_toggle():
    c=Controller(scene=load_scene(ROOT/'scenes/01_ground.json'));v=View(c.physics,1000,650)
    try:
        original=v.camera.distance;v.follow_enabled=True
        assert v.camera.distance<original
        for _ in range(600):v.update_camera(.04)
        fitted=v.camera.distance
        assert fitted<original and fitted<2.5
        v.request_zoom(480);chosen=v.camera.distance
        assert v.follow_enabled
        assert chosen<fitted
        for _ in range(400):
            before=v.camera.distance;v.update_camera(.04)
            assert v.camera.distance==before==chosen
        assert v.camera.distance==pytest.approx(chosen,abs=1e-5)
        # Translate the entire supported robot, as happens during locomotion.
        # The observer still follows its center at the selected scale.
        before_center=v.camera.lookat.copy();q=c.physics.q.copy();anchor=c.anchor.copy();anchor[0,3]+=.4
        c.physics.place(q,c.support,anchor)
        for width,height in ((440,1000),(1500,600)):
            v.resize(width,height);v.camera.azimuth+=15
            for _ in range(300):v.update_camera(.04)
            assert v.camera.distance==pytest.approx(chosen,abs=1e-5)
        assert v.camera.lookat[0]-before_center[0]==pytest.approx(.4,abs=1e-4)
        np.testing.assert_allclose(v.camera.lookat,v.follow_center(),atol=1e-5)
        v.follow_enabled=False;v.follow_enabled=True
        for _ in range(300):v.update_camera(.04)
        assert v.camera.distance==pytest.approx(chosen,abs=1e-5)
        np.testing.assert_array_equal(c.physics.q,q)
    finally:v.close()


def test_zoom_before_follow_and_repeated_wheel_events_remain_adjustable():
    c=Controller(scene=load_scene(ROOT/'scenes/01_ground.json'));v=View(c.physics,1000,650)
    try:
        v.request_zoom(480);near=v.camera.distance
        v.follow_enabled=True
        for _ in range(500):v.update_camera(.04)
        assert v.camera.distance==pytest.approx(near,abs=1e-5)
        v.request_zoom(-240);far=v.camera.distance
        v.request_zoom(-240)
        assert v.camera.distance>far>near and v.follow_enabled
        for _ in range(500):v.update_camera(.04)
        assert v.camera.distance==pytest.approx(v._follow_distance,abs=1e-5)
        v.request_zoom(1e6)
        for _ in range(600):v.update_camera(.04)
        assert v.camera.distance==pytest.approx(.6,abs=1e-5) and v.follow_enabled
        v.request_zoom(-1e6)
        for _ in range(600):v.update_camera(.04)
        assert v.camera.distance==pytest.approx(9,abs=1e-5) and v.follow_enabled
    finally:v.close()
