"""Write the four placeholder spacecraft into assets/satellites.

These are shapes for demonstration, drawn from the general look of each
class of spacecraft as publicly described. They stand for no particular
spacecraft, and none of their figures is a real one: sizes, masses, inertias,
where the anchors are and how the wings unfold are all assumed. Every file
written says so. Real data replaces a file; nothing else changes.

    ./.venv/bin/python tools/build_placeholder_satellites.py
"""
import json,sys
from pathlib import Path
from . import ROOT
import numpy as np
from scipy.spatial.transform import Rotation
from wormlab.kinematics import transform

OUT=ROOT/"assets"/"satellites"
SHAPE_SOURCE="演示用外形：按公开资料里这一类航天器的一般样子画的，不对应任何具体型号，尺寸为假设"
MASS_SOURCE="量级假设：按外形体积和这一类航天器的一般质量范围估的，惯量按匀质长方体计算"
ANCHOR_SOURCE="假设：锚点按 0.5 m 间距布在机器人能站的表面上，真实航天器上的位置和数量未知"
MOVING_SOURCE="假设：铰链位置、弹簧、阻尼和卡滞都是演示用的数值"
BUS=[.78,.74,.62,1];PANEL=[.10,.16,.38,1];WHITE=[.90,.91,.93,1];DARK=[.25,.28,.33,1];GOLD=[.80,.62,.22,1];RADIATOR=[.86,.88,.90,1]


def box(name,size,position,rotation=(0,0,0),color=BUS):
    return {"name":name,"type":"box","size":[s/2 for s in size],"position":list(position),"rotation_deg":list(rotation),"color":color}


def cylinder(name,radius,length,position,rotation=(0,0,0),color=BUS):
    return {"name":name,"type":"cylinder","size":[radius,length/2],"position":list(position),"rotation_deg":list(rotation),"color":color}


def anchor(name,point,normal=(0,0,1),forward=(1,0,0)):
    return {"id":name,"name":name,"surface_point":list(point),"normal":list(normal),"forward":list(forward)}


def cuboid_inertia(mass,size):
    x,y,z=size
    return [mass*(y*y+z*z)/12,mass*(x*x+z*z)/12,mass*(x*x+y*y)/12]


def holder(name,title,x,y,yaw,tool):
    rotation=Rotation.from_euler("z",yaw,degrees=True).as_matrix() @ np.diag([1.,-1.,-1.])
    return {"id":name,"name":title,"pose":np.round(transform(rotation,[x,y,.30]),9).tolist(),"tool":tool}


def write(folder,name,kind,note,camera,parts,mass,envelope,anchors,route,*,holders=(),wings=(),slots=(),objects=(),com=(0,0,0)):
    out=OUT/folder;out.mkdir(parents=True,exist_ok=True)
    def dump(file,data):(out/file).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    dump("manifest.json",{"schema":"wormlab.asset/1","id":folder,"name":name,"class":kind,"note":note,"camera":camera,"files":{"shape":"shape.json","mass":"mass.json","interfaces":"interfaces.json","moving":"moving.json"}})
    dump("shape.json",{"status":"placeholder","source":SHAPE_SOURCE,"parts":parts})
    dump("mass.json",{"status":"placeholder","source":MASS_SOURCE,"mass_kg":mass,"com_m":list(com),"inertia_kg_m2":[round(v,3) for v in cuboid_inertia(mass,envelope)]})
    dump("interfaces.json",{"status":"placeholder","source":ANCHOR_SOURCE,"anchors":anchors,"start":anchors[0]["id"],"route":route,"holders":list(holders),"slots":list(slots),"sockets":[]})
    dump("moving.json",{"status":"placeholder","source":MOVING_SOURCE,"wings":list(wings),"objects":list(objects)})


def leo_flat():
    """A small internet satellite: a flat body, flat antennas underneath, one large wing on one side."""
    parts=[box("bus",(3.4,1.3,.22),(0,0,-.11)),box("antenna_array",(3.0,1.0,.03),(0,0,-.235),color=WHITE),
           box("wing_yoke",(.12,.5,.05),(0,.9,-.11),color=DARK),box("wing",(1.2,3.0,.03),(0,2.65,-.11),color=PANEL),
           box("thruster",(.2,.2,.16),(-1.5,-.5,-.3),color=DARK),box("flap_mast",(.06,.04,.26),(.35,-.29,.13),color=DARK)]
    # Three places a module can sit, each on a pedestal: where it works, where the spare is kept, and where one taken out is parked.
    seats={"bay":("工作位",1.35,-.3),"spare":("备件位",1.35,.3),"park":("停放位",1.55,0.)}
    parts+=[box(f"pedestal_{key}",(.16,.14,.2),(x,y,.1),color=DARK) for key,(_,x,y) in seats.items()]
    slots=[{"id":key,"name":title,"pose":np.round(transform(position=[x,y,.23]),9).tolist()} for key,(title,x,y) in seats.items()]
    handle={"pose":transform(np.diag([1.,-1.,-1.]),[0,0,.05]).tolist(),"width_m":.02}
    modules=[{"id":"m1","name":"模块 1","slot":"bay","size_m":[.12,.10,.06],"mass_kg":.4,"handle":handle,"half_turn":True},
             {"id":"m2","name":"备用模块","slot":"spare","size_m":[.12,.10,.06],"mass_kg":.4,"handle":handle,"half_turn":True}]
    anchors=[anchor(f"a{i+1}",(-1.0+.5*i,0,0)) for i in range(5)]
    # A small panel folded against a mast, to be let go and, where it sticks, helped open.
    flap={"id":"w1","name":"副翼 1","hinge":{"origin":[.35,-.32,.30],"axis":[1,0,0],"stowed":[0,0,1]},"length_m":.3,"width_m":.2}
    write("leo_flat","小型互联网卫星（平板式）","internet_small","演示用占位资产。平板式本体，底面是平板天线，单侧一副大太阳翼；顶面一排五个锚点，两个工具座、一副可展开的副翼，以及工作位、备件位、停放位三个模块槽位和两个模块。",
          {"lookat":[0,.6,0],"distance":6.6,"azimuth":135,"elevation":-28},parts,260.,(3.4,1.3,.22),anchors,["a2","a3","a4","a5","a4","a3","a2","a1"],
          holders=[holder("h1","工具座 1",-.65,.3,90,"gripper"),holder("h2","工具座 2",-.7,-.3,0,"plug")],wings=[flap],slots=slots,objects=modules,com=(0,0,-.11))


def geo_box():
    """A communications satellite: a box body, a wing either side, dish antennas on two faces."""
    parts=[box("bus",(1.6,1.6,2.2),(0,0,-1.1)),box("wing_north_yoke",(.1,.5,.05),(0,1.05,-1.1),color=DARK),box("wing_north",(1.5,4.4,.03),(0,3.5,-1.1),color=PANEL),
           box("wing_south_yoke",(.1,.5,.05),(0,-1.05,-1.1),color=DARK),box("wing_south",(1.5,4.4,.03),(0,-3.5,-1.1),color=PANEL),
           cylinder("dish_east",.75,.05,(1.45,0,-.9),(0,70,0),WHITE),box("dish_east_arm",(.6,.08,.08),(1.05,0,-1.1),color=DARK),
           cylinder("dish_west",.75,.05,(-1.45,0,-.9),(0,-70,0),WHITE),box("dish_west_arm",(.6,.08,.08),(-1.05,0,-1.1),color=DARK),
           cylinder("apogee_engine",.22,.3,(0,0,-2.35),color=DARK)]
    anchors=[anchor(f"a{3*row+column+1}",(-.5+.5*column,-.5+.5*row,0)) for row in range(3) for column in range(3)]
    write("geo_box","通信卫星（箱式）","communications","演示用占位资产。箱式本体，南北两侧各一副太阳翼，东西两面各一个抛物面天线；顶面三乘三共九个锚点。",
          {"lookat":[0,0,-.6],"distance":10.5,"azimuth":140,"elevation":-22},parts,2800.,(1.6,1.6,2.2),anchors,["a2","a3","a6","a9","a8","a7","a4","a5","a2","a1"],com=(0,0,-1.1))


def ir_scope():
    """An infrared satellite: a round body lying on its side, a telescope tube and sunshade at one end, one wing."""
    radius=.7;parts=[cylinder("bus",radius,1.8,(0,0,-radius),(0,90,0)),cylinder("telescope",.48,1.3,(1.55,0,-radius),(0,90,0),DARK),
                    cylinder("sunshade",.62,.5,(2.45,0,-radius),(0,90,0),GOLD),box("wing_yoke",(.1,.45,.05),(-.4,-1.0,-radius),color=DARK),
                    box("wing",(1.3,2.6,.03),(-.4,-2.5,-radius),color=PANEL),box("radiator",(.9,.03,.7),(-.3,.72,-radius),color=RADIATOR)]
    anchors=[]
    for row,angle in enumerate((0,-35,35)):
        turn=np.deg2rad(angle);normal=(0,np.sin(turn),np.cos(turn))
        for column in range(3):
            anchors.append(anchor(f"a{3*row+column+1}",(-.5+.5*column,radius*normal[1],radius*normal[2]-radius),normal))
    write("ir_scope","红外卫星","infrared","演示用占位资产。圆柱形本体横放，一端是望远镜镜筒和遮阳罩，一侧一副太阳翼，另一侧是散热板；圆柱顶部三排共九个锚点。",
          {"lookat":[.6,0,-.5],"distance":7.2,"azimuth":120,"elevation":-24},parts,950.,(3.2,1.4,1.4),anchors,["a2","a3","a6","a5","a4","a1","a7","a8","a9","a3","a2","a1"],com=(.3,0,-radius))


def compute_large():
    """A large computing satellite: a body with a boom, very large wings, and radiators hung from the boom."""
    parts=[box("bus",(2.4,1.2,1.0),(0,0,-.5)),box("boom",(3.0,.3,.24),(2.7,0,-.12),color=DARK),
           box("wing_port_yoke",(.12,.6,.06),(0,.9,-.5),color=DARK),box("wing_port",(2.2,6.0,.04),(0,4.2,-.5),color=PANEL),
           box("wing_starboard_yoke",(.12,.6,.06),(0,-.9,-.5),color=DARK),box("wing_starboard",(2.2,6.0,.04),(0,-4.2,-.5),color=PANEL),
           box("radiator_port",(2.4,.04,1.8),(2.8,.42,-1.25),color=RADIATOR),box("radiator_starboard",(2.4,.04,1.8),(2.8,-.42,-1.25),color=RADIATOR),
           box("compute_bay",(1.6,.9,.3),(0,0,-1.15),color=WHITE)]
    anchors=[anchor(f"a{i+1}",(-1.0+.5*i,0,0)) for i in range(10)]
    write("compute_large","大尺寸算力卫星","computing_large","演示用占位资产。本体带一根桁架，两侧是超大面积太阳翼，桁架下挂两块大散热板；本体顶面和桁架顶面一排十个锚点。",
          {"lookat":[1.2,0,-.5],"distance":14.,"azimuth":135,"elevation":-24},parts,5200.,(5.4,1.2,1.0),anchors,[f"a{i}" for i in range(2,11)]+[f"a{i}" for i in range(9,0,-1)],com=(.6,0,-.5))


def build_all(out_dir: Path | None = None) -> list[Path]:
    global OUT
    prev_out = OUT
    target_out = Path(out_dir) if out_dir is not None else prev_out
    written: list[Path] = []
    try:
        OUT = target_out
        for build in (leo_flat, geo_box, ir_scope, compute_large):
            build()
            dest = OUT / build.__name__
            print("已写入", dest)
            written.append(dest)
    finally:
        OUT = prev_out
    return written
