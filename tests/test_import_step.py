"""Bringing a CAD model in as an asset: the boxes laid round it hold all of it, anchors get room, and a body of meshes is drawn without being run into."""
import json
from pathlib import Path
import struct
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"tools"))
import import_step
from wormlab.assets import load_asset,scene_from_asset
from wormlab.scenarios import SceneSpec
from wormlab.scene import Physics
from wormlab.config import RobotConfig


def test_boxes_hold_every_piece_and_are_no_more_than_allowed():
    rng=np.random.default_rng(3);low=rng.uniform(-1,1,(300,3));pieces=np.c_[low,low+rng.uniform(0,.3,(300,3))]
    # A plate with no thickness, and a piece inside another.
    pieces[0]=[0,0,0,1,1,0];pieces[1]=[.2,.2,-.001,.4,.4,.001]
    boxes,_=import_step.enclose(pieces,most=20)
    assert len(boxes)<=20
    for piece in pieces:
        assert any((piece[:3]>=box[:3]-1e-9).all() and (piece[3:]<=box[3:]+1e-9).all() for box in boxes),piece
    assert ((boxes[:,3:]-boxes[:,:3])>=2*import_step.THIN_M-1e-12).all()


def test_a_slanted_wall_is_boxed_along_its_outline_and_a_slanted_plate_by_a_box_turned_to_it():
    import trimesh
    from scipy.spatial.transform import Rotation
    # A six-sided prism, sides aslant to the axes: the upright box round it takes up much more than it does.
    prism=trimesh.creation.cylinder(radius=.54,height=.9,sections=6)
    held=import_step.turned_boxes(prism)
    assert held is not None and len(held["boxes"])==6
    def inside(point,box):
        turn=Rotation.from_euler("xyz",box["rotation_deg"],degrees=True).as_matrix()
        return bool((np.abs(turn.T@(point-np.asarray(box["position"])))<=np.asarray(box["size"])+1e-6).all())
    for point in prism.vertices:
        assert any(inside(point,box) for box in held["boxes"]),point
    # None of the boxes reaches out past the prism's sides.
    for box in held["boxes"]:
        turn=Rotation.from_euler("xyz",box["rotation_deg"],degrees=True).as_matrix();half=np.asarray(box["size"])
        corners=np.asarray(box["position"])+np.array([[sx,sy,sz] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)])*half@turn.T
        assert (np.linalg.norm(corners[:,:2],axis=1)<=.54+.0005).all()
    # A plate lying aslant: one box turned to fit it, far smaller than the upright one.
    plate=trimesh.creation.box(extents=[.4,.01,.3]);plate.apply_transform(trimesh.transformations.rotation_matrix(np.pi/3,[0,0,1]))
    fitted=import_step.fitted_box(plate)
    assert fitted is not None and np.prod(fitted["boxes"][0]["size"])*8<.1*np.prod(np.ptp(plate.vertices,axis=0))
    assert all(inside(point,fitted["boxes"][0]) for point in plate.vertices)
    # An upright box that holds its piece closely is left as it is.
    assert import_step.turned_boxes(trimesh.creation.box(extents=[.5,.5,.5])) is None and import_step.fitted_box(trimesh.creation.box(extents=[.5,.5,.5])) is None
    # A fit that comes left-handed (as it does for some pieces of published models) still gives a box that holds the piece.
    from types import SimpleNamespace
    mirrored=np.array(plate.bounding_box_oriented.primitive.transform,dtype=float);mirrored[:3,0]=-mirrored[:3,0]
    if np.linalg.det(mirrored[:3,:3])>0:mirrored[:3,1]=-mirrored[:3,1]
    odd=SimpleNamespace(vertices=plate.vertices,bounding_box_oriented=SimpleNamespace(primitive=SimpleNamespace(transform=mirrored,extents=plate.bounding_box_oriented.primitive.extents)))
    assert np.linalg.det(mirrored[:3,:3])<0 and all(inside(point,import_step.fitted_box(odd)["boxes"][0]) for point in plate.vertices)


def test_few_pieces_are_kept_as_they_are():
    pieces=np.array([[0,0,0,1,1,1],[2,0,0,3,1,1.]]);boxes,before=import_step.enclose(pieces)
    assert len(boxes)==2 and abs(import_step.volume(boxes).sum()-before)<1e-12


def test_placeholder_anchors_stand_clear_of_what_sticks_out():
    body=[-.5,-.5,-.4,.5,.5,0.];mast=[.2,.1,0,.3,.2,.6]
    points,normal,forward=import_step.anchors_on(np.array([body,mast]))
    assert len(points)>=2 and abs(np.linalg.norm(normal)-1)<1e-12 and abs(normal @ forward)<1e-12
    for point in points:
        # On a face of the body, and nothing within the room an anchor needs above it.
        assert min(abs(point[i]-body[i+3*(normal[i]>0)]) for i in range(3) if normal[i])<1e-9
        if normal[2]>0:assert np.hypot(point[0]-.25,point[1]-.15)>import_step.ROOM_RADIUS_M


def test_a_body_of_meshes_is_drawn_and_only_its_boxes_are_kept_clear_of(tmp_path):
    folder=tmp_path/"plate";(folder/"meshes").mkdir(parents=True)
    # A binary STL of one plate, each of its two triangles written both ways round, as the import writes them.
    corners=[(-.6,-.4,0),(.6,-.4,0),(.6,.4,0),(-.6,.4,0)];faces=((0,1,2),(0,2,3),(0,2,1),(0,3,2))
    data=bytes(80)+struct.pack("<I",len(faces))+b"".join(struct.pack("<12fH",0,0,1,*corners[a],*corners[b],*corners[c],0) for a,b,c in faces)
    (folder/"meshes"/"00.stl").write_bytes(data)
    files={"manifest":{"schema":"wormlab.asset/1","id":"plate","name":"平板","files":{name:name+".json" for name in ("shape","mass","interfaces","moving")}},
           "shape":{"status":"measured","source":"测试用","meshes":[{"file":"meshes/00.stl","color":[.2,.4,.6,1]}],
                    "parts":[{"name":"box_00","type":"box","size":[.6,.4,.01],"position":[0,0,-.01],"visible":False}]},
           "mass":{"status":"placeholder","source":"测试用","mass_kg":300.,"com_m":[0,0,0],"inertia_kg_m2":[20.,40.,60.]},
           "interfaces":{"status":"placeholder","source":"测试用","start":"a1","route":["a2","a1"],
                         "anchors":[{"id":"a1","name":"a1","surface_point":[-.2,0,0],"normal":[0,0,1],"forward":[1,0,0]},{"id":"a2","name":"a2","surface_point":[.2,0,0],"normal":[0,0,1],"forward":[1,0,0]}]},
           "moving":{"status":"placeholder","source":"测试用","wings":[],"objects":[]}}
    for name,content in files.items():(folder/(name+".json")).write_text(json.dumps(content,ensure_ascii=False),encoding="utf-8")
    scene=scene_from_asset(load_asset(folder))
    assert scene.meshes==[{"file":str(folder/"meshes"/"00.stl"),"color":[.2,.4,.6,1]}] and scene.obstacles[0]["color"][3]==0
    again=SceneSpec.from_dict(json.loads(json.dumps(scene.to_dict())));assert again.meshes==scene.meshes
    physics=Physics(RobotConfig(),again);model=physics.model
    mesh=model.geom("body_mesh_0");assert model.geom_contype[mesh.id]==0 and model.geom_conaffinity[mesh.id]==0
    assert model.geom_rgba[model.geom("box_00").id][3]==0 and not physics.penetration()


def test_spacecraft_materials_double_sided_normals_and_wing_meshes(tmp_path):
    import trimesh
    # Diagnostic neon CAD colours become physical spacecraft materials with specular highlights.
    for raw in ([1.,0.,1.,1.],[1.,.32,0.,1.],[0.,0.,0.,1.],[0.,1.,1.,1.]):
        mat=import_step.spacecraft_material(raw)
        assert len(mat["color"])==4 and mat["color"][:3]!=[0.,0.,0.] and 0<=mat["specular"]<=1 and 0<=mat["shininess"]<=1
    # Double-sided open shells separate front and back vertices so MuJoCo keeps smooth normals without z-fighting.
    quad=trimesh.Trimesh([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[[0,1,2],[0,2,3]],process=False)
    doubled=import_step._double_sided(quad)
    assert len(doubled.vertices)==2*len(quad.vertices) and len(doubled.faces)==2*len(quad.faces)
    # Body and wing CAD meshes carry materials, while collision stays on boxes and wing_0_panel.
    folder=tmp_path/"sat";(folder/"meshes").mkdir(parents=True)
    doubled.export(str(folder/"meshes"/"body.stl"));doubled.export(str(folder/"meshes"/"wing.stl"))
    files={"manifest":{"schema":"wormlab.asset/1","id":"sat","name":"测试星","files":{name:name+".json" for name in ("shape","mass","interfaces","moving")}},
           "shape":{"status":"measured","source":"测试用","meshes":[{"file":"meshes/body.stl","color":[.78,.59,.21,1],"specular":.84,"shininess":.72,"reflectance":.1}],
                    "parts":[{"name":"box_00","type":"box","size":[.6,.4,.01],"position":[0,0,-.01],"visible":False}]},
           "mass":{"status":"placeholder","source":"测试用","mass_kg":400.,"com_m":[0,0,0],"inertia_kg_m2":[30.,50.,70.]},
           "interfaces":{"status":"placeholder","source":"测试用","start":"a1","route":["a2","a1"],
                         "anchors":[{"id":"a1","name":"a1","surface_point":[-.2,0,0],"normal":[0,0,1],"forward":[1,0,0]},
                                    {"id":"a2","name":"a2","surface_point":[.2,0,0],"normal":[0,0,1],"forward":[1,0,0]}],
                         "inspections":[{"id":"cam","name":"红外镜头","point":[0,0,0],"normal":[0,0,1],"distance_m":.25}]},
           "moving":{"status":"placeholder","source":"测试用","objects":[],
                     "wings":[{"id":"w1","name":"右太阳翼","hinge":{"origin":[.65,0,.05],"axis":[0,0,1],"stowed":[0,-1,0]},
                               "length_m":.8,"width_m":.5,"push_along_m":.26,
                               "meshes":[{"file":"meshes/wing.stl","color":[.09,.16,.34,1],"specular":.68,"shininess":.74,"reflectance":.09}]}]}}
    for name,content in files.items():(folder/(name+".json")).write_text(json.dumps(content,ensure_ascii=False),encoding="utf-8")
    scene=scene_from_asset(load_asset(folder))
    assert scene.inspections[0]["name"]=="红外镜头" and scene.wings[0]["push_along_m"]==.26 and len(scene.wings[0]["meshes"])==1
    physics=Physics(RobotConfig(),scene);model=physics.model
    assert model.material("body_mat_0").id>=0 and model.material("wing_0_mat_0").id>=0
    panel=model.geom("wing_0_panel");wmesh=model.geom("wing_0_mesh_0")
    assert model.geom_group[panel.id]==4 and model.geom_contype[panel.id]>0 and model.geom_contype[wmesh.id]==0 and not physics.penetration()


def _glb(document,binary):
    """A GLB file's bytes from its JSON and its binary part."""
    text=json.dumps(document).encode();text+=b" "*(-len(text)%4);binary=bytes(binary)+b"\0"*(-len(binary)%4)
    return struct.pack("<4sII",b"glTF",2,12+8+len(text)+8+len(binary))+struct.pack("<I4s",len(text),b"JSON")+text+struct.pack("<I4s",len(binary),b"BIN\0")+binary


def _plate():
    """A plate a metre by half a metre lying in X and Z, a little way up Y: +Y is up in a GLB file."""
    points=np.array([[0,.2,0],[1,.2,0],[1,.2,.5],[0,.2,.5]],dtype=np.float32);faces=np.array([[0,2,1],[0,3,2]],dtype=np.uint32)
    return points,faces


def test_a_published_model_is_read_whether_it_is_packed_with_draco_or_meshopt_or_not_at_all(tmp_path):
    import pytest
    DracoPy=pytest.importorskip("DracoPy");meshoptimizer=pytest.importorskip("meshoptimizer")
    sys.path.insert(0,str(ROOT))
    from wormlab.cli._asset_read_glb import UPRIGHT,read
    points,faces=_plate();red=[.5,.0,.0,1.]
    material=[{"name":"paint","pbrMetallicRoughness":{"baseColorFactor":red,"roughnessFactor":.4,"metallicFactor":0.}}]
    node=[{"name":"plate","mesh":0,"translation":[0.,1.,0.],"scale":[2.,2.,2.]}]
    # As it is.
    plain=points.tobytes()+faces.tobytes()
    files={"plain":_glb({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":node,"materials":material,
                         "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],"buffers":[{"byteLength":len(plain)}],
                         "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48},{"buffer":0,"byteOffset":48,"byteLength":24}],
                         "accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"},{"bufferView":1,"componentType":5125,"count":6,"type":"SCALAR"}]},plain)}
    # Packed with Draco: the surface names the view its packed bytes are in.
    packed=DracoPy.encode(points,faces,quantization_bits=16)
    files["draco"]=_glb({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":node,"materials":material,
                         "extensionsUsed":["KHR_draco_mesh_compression"],"extensionsRequired":["KHR_draco_mesh_compression"],
                         "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0,"extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0}}}}]}],
                         "buffers":[{"byteLength":len(packed)}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":len(packed)}],
                         "accessors":[{"componentType":5126,"count":4,"type":"VEC3"},{"componentType":5125,"count":6,"type":"SCALAR"}]},packed)
    # Packed with Meshopt, its points kept as whole numbers that the node's scale makes metres of: a stand-in buffer is named for whoever cannot unpack.
    whole=np.c_[np.round(points*1000).astype(np.int16),np.zeros(4,dtype=np.int16)]
    one=bytes(meshoptimizer.encode_vertex_buffer(whole.view(np.uint8).reshape(4,8),4,8));two=bytes(np.asarray(meshoptimizer.encode_index_buffer(faces.ravel().astype(np.uint32),6,4)))
    small=[{"name":"plate","mesh":0,"translation":[0.,1.,0.],"scale":[.002,.002,.002]}]
    files["meshopt"]=_glb({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":small,"materials":material,
                           "extensionsUsed":["EXT_meshopt_compression","KHR_mesh_quantization"],"extensionsRequired":["EXT_meshopt_compression","KHR_mesh_quantization"],
                           "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],
                           "buffers":[{"byteLength":len(one)+len(two)},{"byteLength":56,"extensions":{"EXT_meshopt_compression":{"fallback":True}}}],
                           "bufferViews":[{"buffer":1,"byteOffset":0,"byteLength":32,"byteStride":8,"extensions":{"EXT_meshopt_compression":{"buffer":0,"byteOffset":0,"byteLength":len(one),"byteStride":8,"count":4,"mode":"ATTRIBUTES"}}},
                                          {"buffer":1,"byteOffset":32,"byteLength":24,"extensions":{"EXT_meshopt_compression":{"buffer":0,"byteOffset":len(one),"byteLength":len(two),"byteStride":4,"count":6,"mode":"TRIANGLES"}}}],
                           "accessors":[{"bufferView":0,"componentType":5122,"count":4,"type":"VEC3"},{"bufferView":1,"componentType":5125,"count":6,"type":"SCALAR"}]},one+two)
    for name,data in files.items():
        (tmp_path/f"{name}.glb").write_bytes(data)
        scene,found=read(tmp_path/f"{name}.glb")
        (node_name,),=[list(scene.graph.nodes_geometry)]
        placed,held=scene.graph[node_name];mesh=scene.geometry[held]
        stands=(UPRIGHT @ placed @ np.c_[mesh.vertices,np.ones(len(mesh.vertices))].T).T[:,:3]
        # Twice the size and a metre up, as its node has it; stood with +Z up, the plate lies in X and Y at 1.4 m.
        assert np.allclose(stands.min(axis=0),[0.,-1.,1.4],atol=2e-3) and np.allclose(stands.max(axis=0),[2.,0.,1.4],atol=2e-3),name
        import trimesh
        assert len(mesh.faces)==2 and abs(trimesh.Trimesh(stands,mesh.faces,process=False).area-2.)<.01 and found["surfaces"]==1 and found["nodes"]==["plate"] and found["pictured"]==0
        # The colour is as it is shown on a screen: half of full red as light is nearly three quarters of it to the eye.
        assert np.allclose(np.asarray(mesh.visual.material.main_color)/255,[.735,0.,0.,1.],atol=.01)
    assert read(tmp_path/"plain.glb")[1]["packing"]==[] and read(tmp_path/"draco.glb")[1]["packing"]==["KHR_draco_mesh_compression"]
    assert read(tmp_path/"meshopt.glb")[1]["packing"]==["EXT_meshopt_compression","KHR_mesh_quantization"]
    # What cannot be read is said, not drawn wrong.
    odd=json.loads(files["plain"][20:20+struct.unpack("<I",files["plain"][12:16])[0]]);odd["extensionsRequired"]=["KHR_materials_variants_unknown"]
    (tmp_path/"odd.glb").write_bytes(_glb(odd,plain))
    with pytest.raises(ValueError,match="读不了的扩展"):read(tmp_path/"odd.glb")
    with pytest.raises(ValueError,match="glTF 2.0"):(tmp_path/"not.glb").write_bytes(b"solid nothing");read(tmp_path/"not.glb")


def test_a_published_model_becomes_an_asset_drawn_in_its_own_colours_and_kept_clear_of(tmp_path):
    import pytest
    pytest.importorskip("DracoPy");pytest.importorskip("fast_simplification")
    import trimesh
    # A spacecraft of a kind: a body two metres across with a panel out to one side, +Y up as a GLB file has it.
    body=trimesh.creation.box(extents=[2.,1.,2.]);panel=trimesh.creation.box(extents=[3.,.04,1.],transform=trimesh.transformations.translation_matrix([2.5,.3,0.]))
    scene=trimesh.Scene()
    for part,colour in ((body,[.8,.6,.1,1.]),(panel,[.02,.05,.2,1.])):
        part.visual=trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=colour));scene.add_geometry(part)
    source=tmp_path/"craft.glb";source.write_bytes(scene.export(file_type="glb"))
    report=import_step.build(source,tmp_path/"craft","craft","试验星","test",30000,800.,2.,scale=.5,credit="测试用模型")
    # Half the size it was made, stood with +Z up: the panel reaches out along X and the body is a metre across.
    assert np.allclose(report["size_m"],[2.5,1.,.5],atol=.01) and report["mesh_files"]==2 and report["anchors"]>=1
    asset=load_asset(tmp_path/"craft");shape=json.loads((tmp_path/"craft"/"shape.json").read_text(encoding="utf-8"))
    assert "craft.glb" in shape["source"] and "测试用模型" in shape["source"] and "尺寸乘以 0.5" in shape["source"]
    # Drawn in the colours it came in, as they are shown on a screen, not in the finishes a CAD layer colour stands for.
    assert np.allclose(sorted(mesh["color"][2] for mesh in shape["meshes"]),[.349,.484],atol=.01) and all(mesh["specular"]==.55 for mesh in shape["meshes"])
    built=scene_from_asset(asset,config=RobotConfig())
    assert Physics(RobotConfig(),built).penetration()<1e-6 and len(built.obstacles)==report["boxes"]
    with pytest.raises(ValueError,match="缩放"):import_step.build(source,tmp_path/"bad","bad","x","",30000,0.,2.,scale=0.)


def test_a_picture_laid_on_a_surface_becomes_a_few_colours_and_a_map_of_normals_in_its_place_is_passed_over(tmp_path):
    import io
    import pytest
    from PIL import Image
    sys.path.insert(0,str(ROOT))
    from wormlab.cli._asset_read_glb import read
    # Two plates, each of two faces, one laid on each half of the picture.
    points=np.array([[0,0,0],[1,0,0],[1,0,1],[0,0,1],[1.5,0,0],[2.5,0,0],[2.5,0,1],[1.5,0,1]],dtype=np.float32)
    where=np.array([[.1,.1],[.4,.1],[.4,.9],[.1,.9],[.6,.1],[.9,.1],[.9,.9],[.6,.9]],dtype=np.float32)
    faces=np.array([[0,2,1],[0,3,2],[4,6,5],[4,7,6]],dtype=np.uint32)

    def model(colours):
        held=io.BytesIO();Image.fromarray(colours,"RGB").save(held,"PNG");picture=held.getvalue();picture+=b"\0"*(-len(picture)%4)
        data=points.tobytes()+where.tobytes()+faces.tobytes()+picture;at=[0,96,160,208]
        return _glb({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"plate","mesh":0}],
                     "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],"textures":[{"source":0}],"images":[{"bufferView":3,"mimeType":"image/png"}],
                     "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":0}]}],"buffers":[{"byteLength":len(data)}],
                     "bufferViews":[{"buffer":0,"byteOffset":at[0],"byteLength":96},{"buffer":0,"byteOffset":at[1],"byteLength":64},{"buffer":0,"byteOffset":at[2],"byteLength":48},{"buffer":0,"byteOffset":at[3],"byteLength":len(picture)}],
                     "accessors":[{"bufferView":0,"componentType":5126,"count":8,"type":"VEC3"},{"bufferView":1,"componentType":5126,"count":8,"type":"VEC2"},{"bufferView":2,"componentType":5125,"count":12,"type":"SCALAR"}]},data)

    painted=np.zeros((64,64,3),dtype=np.uint8);painted[:,:32]=[200,40,30];painted[:,32:]=[20,40,160]
    (tmp_path/"painted.glb").write_bytes(model(painted))
    scene,found=read(tmp_path/"painted.glb")
    assert found["pictured"]==1 and found["painted"]==2 and found["misplaced"]==0 and found["surfaces"]==2
    seen=sorted((tuple(np.round(np.asarray(mesh.visual.material.main_color[:3])/255,2)),len(mesh.faces)) for mesh in scene.geometry.values())
    # Each half in its own colour, as the picture shows it, with the faces that lie in it.
    assert [count for _,count in seen]==[2,2] and np.allclose(seen[0][0],[.08,.16,.63],atol=.02) and np.allclose(seen[1][0],[.78,.16,.12],atol=.02)
    # A picture that is a map of normals, put where the colours belong: not painted from, and said so.
    normals=np.zeros((64,64,3),dtype=np.uint8);normals[:]=[128,128,255];normals[::7,::5]=[120,136,250]
    (tmp_path/"normals.glb").write_bytes(model(normals))
    scene,found=read(tmp_path/"normals.glb")
    (mesh,),=[list(scene.geometry.values())]
    assert found["pictured"]==1 and found["misplaced"]==1 and found["painted"]==0 and len(mesh.faces)==4 and tuple(mesh.visual.material.main_color)==(255,255,255,255)


def test_anchors_keep_off_what_a_published_model_shows_to_be_solar_cells_or_optics(tmp_path):
    import pytest
    pytest.importorskip("fast_simplification")
    import trimesh
    # By what a part is called, and by the dark blue of cells and coated glass; a grey or gold panel of the body bears one.
    assert not import_step.bears_anchors("solar-panel own #10141c",[.5,.5,.5]) and not import_step.bears_anchors("body",[.1,.13,.3]) and not import_step.bears_anchors("BUS dish",[.9,.9,.9])
    assert import_step.bears_anchors("body own #c3c8cf",[.76,.78,.81]) and import_step.bears_anchors("",[.8,.6,.2]) and import_step.bears_anchors("instruments",[.9,.9,.9],by_name=False)
    # A craft: a body, and a wing of cells to one side as broad as the body's top and lying level with it.
    body=trimesh.creation.box(extents=[1.6,.8,1.6]);wing=trimesh.creation.box(extents=[2.4,.03,1.6],transform=trimesh.transformations.translation_matrix([2.1,.385,0.]))
    def craft(wing_colour,wing_name):
        scene=trimesh.Scene()
        for part,colour,name in ((body,[.6,.6,.6,1.],"bus"),(wing,wing_colour,wing_name)):
            mesh=part.copy();mesh.visual=trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=colour,name=name));scene.add_geometry(mesh,geom_name=name,node_name=name)
        path=tmp_path/f"{wing_name}.glb";path.write_bytes(scene.export(file_type="glb"));return path
    report=import_step.build(craft([.02,.03,.12,1.],"cells"),tmp_path/"craft","craft","试验星","test",30000,500.,2.)
    shape=json.loads((tmp_path/"craft"/"shape.json").read_text(encoding="utf-8"));laid=json.loads((tmp_path/"craft"/"interfaces.json").read_text(encoding="utf-8"))
    # The wing has boxes of its own, named for what it is, and is still kept clear of; no anchor stands on it.
    assert sorted({part["name"].split("_")[0] for part in shape["parts"]})==["box","panel"] and "避开了太阳电池" in laid["source"] and report["anchors"]>=2
    assert all(anchor["surface_point"][0]<.85 for anchor in laid["anchors"])
    # The same wing in the body's grey, called nothing that says what it is, is taken for structure like the rest.
    plain=import_step.build(craft([.6,.6,.6,1.],"side"),tmp_path/"plain","plain","试验星","test",30000,500.,2.)
    assert {part["name"].split("_")[0] for part in json.loads((tmp_path/"plain"/"shape.json").read_text(encoding="utf-8"))["parts"]}=={"box"}
    assert "避开" not in json.loads((tmp_path/"plain"/"interfaces.json").read_text(encoding="utf-8"))["source"]
