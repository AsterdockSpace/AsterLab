"""Art-directed background remains finite, periodic and independent of lights."""
import importlib.util,json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from wormlab.config import ROOT,RobotConfig
from wormlab.scene import build_xml
from wormlab.scenarios import load_scene
import xml.etree.ElementTree as ET

spec=importlib.util.spec_from_file_location('orbit_builder',ROOT/'tools/build_orbit_sky.py')
orbit=importlib.util.module_from_spec(spec);spec.loader.exec_module(orbit)


@pytest.mark.skipif(not (ROOT/'assets'/orbit.STAR_MAP).is_file(),reason='星图源文件未下载；运行 tools/fetch_sky_sources.py')
def test_star_field_is_dark_with_stars_and_continuous_at_longitude_seam():
    rng=np.random.default_rng(40);d=rng.normal(size=(20000,3));d/=np.linalg.norm(d,axis=1)[:,None]
    rgb=orbit.deep_space(d)
    assert rgb.shape==(20000,3) and np.isfinite(rgb).all() and rgb.min()>=0
    # Space is black between the stars, and the stars are there.
    assert np.median(rgb)<.01 and rgb.max()>.3
    for latitude in (-1.,-.3,.2,1.):
        rays=[]
        for longitude in (-np.pi+1e-7,np.pi-1e-7):
            rays.append(np.array([np.cos(latitude)*np.cos(longitude),np.cos(latitude)*np.sin(longitude),np.sin(latitude)])@orbit.STAR_ROTATION)
        np.testing.assert_allclose(*orbit.deep_space(np.array(rays)),atol=1e-4)


def test_background_preserves_stable_headlight_and_overhead_light():
    xml=ET.fromstring(build_xml(RobotConfig(),load_scene(ROOT/'scenes/01_ground.json')))
    head=xml.find('./visual/headlight')
    assert head.attrib=={'diffuse':'0.75 0.75 0.75','ambient':'0.35 0.35 0.35','specular':'0.2 0.2 0.2'}
    lights=xml.findall('./worldbody/light');assert len(lights)==1
    np.testing.assert_allclose(np.fromstring(lights[0].get('pos'),sep=' '),[1,-1,3])
    np.testing.assert_allclose(np.fromstring(lights[0].get('dir'),sep=' '),[-.3,.2,-1])
    manifest=json.loads((ROOT/'assets/orbit_skybox_manifest.json').read_text(encoding='utf-8'))
    assert manifest['deep_space']['changes_scene_lights'] is False
