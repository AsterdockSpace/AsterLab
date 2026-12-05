"""Bring a spacecraft's CAD model in as an asset the robot can be put on.

    ./.venv/bin/python tools/import_step.py outputs/T5整星布局包络.stp --id t5_envelope --name "T5 整星包络" --class infrared

A STEP file is turned into the four files of an asset (see wormlab/assets.py):

    shape.json       what is drawn: the model's surfaces as meshes with spacecraft materials, cut down to a
                     number of faces that draws quickly while keeping optical mirrors smooth; and what the
                     robot keeps clear of: boxes laid round the model's pieces
    mass.json        a placeholder, unless the mass is given: a STEP file of surfaces says nothing of mass
    interfaces.json  anchors across the spacecraft's surfaces, tool holders and key module inspection targets
    moving.json      articulated parts such as deployable solar wings, where known; empty for unknown envelopes

The boxes are on the safe side. Each connected piece of the model gets the box
round it, pieces inside others are dropped, and neighbours are joined until no
more than the scene allows are left; a join only ever encloses more. The robot
therefore keeps clear of the model by at least what it would of the true shape,
and of some empty corners besides. How much was added is printed.

Needs the packages of requirements-tools.txt. The model itself is not copied:
the asset holds only what was derived from it, and says which file that was.
The asset is written under assets/imported, which the repository leaves out,
since a customer's model is theirs to share; give --out to put it elsewhere.
"""
import argparse,colorsys,hashlib,json,sys,tempfile
from pathlib import Path
from . import ROOT
import numpy as np
from scipy.spatial.transform import Rotation
from ..i18n import tr

#: The scene takes no more obstacles than this; a few are left for what a scene adds of its own.
MOST_BOXES=56
#: A plate with no thickness still has to be something the robot can be measured against.
THIN_M=.002
#: How a piece is drawn goes by its size: under TINY_M across it is the box round it; BROAD_M across or more with
#: no more than SMALL_FACES faces it is left as it is; anything else is cut down, to no fewer than FLOOR_FACES faces.
TINY_M=.05;BROAD_M=.3;SMALL_FACES=400;FLOOR_FACES=60
#: A piece PRISM_M across or more whose outline, seen along one axis, takes up no more than LOOSE of the box round it is boxed by that outline instead:
#: by turned boxes along the sides of a polygon of no more than FACETS sides drawn round it. No more than MOST_TURNED boxes are spent so.
#: and only on pieces whose own box takes up SAVED_M3 more than their outline does. Any other piece, as a plate lying on a wall that runs aslant, whose
#: upright box is more than twice the box that fits it and larger by SAVED_SMALL_M3, is boxed by that fitting box, turned as it is.
PRISM_M=.3;LOOSE=.88;FACETS=8;MOST_TURNED=32;SAVED_M3=.05;SAVED_SMALL_M3=.002
#: What joining two boxes costs is the room a robot loses by it: each box is counted as large as it is to an arm this thick that has to keep off it.
ARM_M=.06
SPACING_M=.4;INSET_M=.12;ROOM_RADIUS_M=.10;ROOM_HEIGHT_M=.40
T5_SHA256_PREFIX="f810a52e014ab816"

#: Physical spacecraft surface materials replacing diagnostic CAD layer colours.
MATERIALS={
    "bus_panel":   {"color":[.74,.77,.81,1.],"specular":.62,"shininess":.66,"reflectance":.06},
    "alloy":       {"color":[.66,.70,.76,1.],"specular":.85,"shininess":.78,"reflectance":.10},
    "mli_gold":    {"color":[.78,.59,.21,1.],"specular":.84,"shininess":.72,"reflectance":.10},
    "solar_cell":  {"color":[.085,.155,.335,1.],"specular":.68,"shininess":.74,"reflectance":.09},
    "radiator":    {"color":[.86,.89,.93,1.],"specular":.82,"shininess":.78,"reflectance":.12},
    "thermal_wht": {"color":[.85,.88,.91,1.],"specular":.52,"shininess":.60,"reflectance":.04},
    "baffle_blk":  {"color":[.07,.08,.10,1.],"specular":.10,"shininess":.18,"reflectance":.00},
    "graphite":    {"color":[.22,.25,.30,1.],"specular":.46,"shininess":.56,"reflectance":.03},
    "bezel_ti":    {"color":[.38,.42,.48,1.],"specular":.88,"shininess":.80,"reflectance":.12},
    "ir_mirror":   {"color":[.88,.68,.23,1.],"specular":.96,"shininess":.90,"reflectance":.18},
    "optic_dark":  {"color":[.15,.19,.26,1.],"specular":.78,"shininess":.82,"reflectance":.08},
}


def spacecraft_material(colour):
    """Map raw CAD engineering layer colours (neon orange, magenta, cyan, pitch black) to physical spacecraft finishes."""
    r,g,b=float(colour[0]),float(colour[1]),float(colour[2])
    h,s,v=colorsys.rgb_to_hsv(r,g,b)
    if v<.06:return dict(MATERIALS["radiator"])
    if v<.28 and s<.35:return dict(MATERIALS["graphite"])
    if s<.18:return dict(MATERIALS["thermal_wht"] if v>.82 else MATERIALS["bus_panel"] if v>.68 else MATERIALS["alloy"])
    # Warm reds, oranges and yellows in CAD envelopes become Kapton gold MLI insulation.
    if h<.18 or h>.90:return dict(MATERIALS["mli_gold"])
    # Deep blues become GaAs photovoltaic or dark optical coatings; vivid cyans/greens become anodized alloy.
    if .55<=h<=.72 and v<.70:return dict(MATERIALS["solar_cell"] if s>.55 else MATERIALS["bus_panel"])
    return dict(MATERIALS["alloy"])


def _double_sided(mesh,sep=1.5e-4):
    """Write both sides of open CAD shells with distinct vertices so MuJoCo keeps smooth normals without z-fighting."""
    import trimesh
    v=np.asarray(mesh.vertices,dtype=float);f=np.asarray(mesh.faces,dtype=int)
    if not len(f):return mesh
    fn=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]);vn=np.zeros_like(v)
    np.add.at(vn,f[:,0],fn);np.add.at(vn,f[:,1],fn);np.add.at(vn,f[:,2],fn)
    norms=np.linalg.norm(vn,axis=1,keepdims=True)
    vn=np.where(norms>1e-12,vn/np.maximum(norms,1e-12),[0.,0.,1.])
    return trimesh.Trimesh(np.vstack((v,v-sep*vn)),np.vstack((f,f[:,::-1]+len(v))),process=False)


#: What a published model calls the parts no anchor belongs on: solar cells, optics, antennas, and the blankets and shades that bear no load.
NO_ANCHOR=("solar","panel","array","wing","reflector","dish","antenna","instrument","camera","lens","optic","sunshade","shade","foil","blanket","mast")


def bears_anchors(label,colour,by_name=True):
    """Whether a surface of a published model can be taken for structure an anchor might sit on, by what the model calls it and by its colour: the dark blue of solar cells and coated optics is neither."""
    if by_name and any(word in str(label).lower() for word in NO_ANCHOR):return False
    hue,strength,light=colorsys.rgb_to_hsv(*(float(v) for v in colour[:3]))
    return not (.55<=hue<=.72 and strength>.15 and light<.70)


def pieces(scene,transform=None,called=None):
    """The model as it comes out of the converter: its groups of surfaces, each with its colour, and the connected pieces of each. ``called``, a list, is filled with what the model calls each group."""
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    groups=[];parts=[]
    for node in scene.graph.nodes_geometry:
        placed,name=scene.graph[node];found=scene.geometry[name]
        if not hasattr(found,"faces") or not len(found.faces):continue
        mesh=found.copy()
        mesh.apply_transform(placed if transform is None else transform @ placed)
        mesh.merge_vertices(digits_vertex=5)
        try:colour=[round(float(v)/255,3) for v in mesh.visual.material.main_color]
        except Exception:colour=[.7,.72,.75,1.]
        near=mesh.face_adjacency;count=len(mesh.faces);own=[]
        if len(near):_,labels=connected_components(coo_matrix((np.ones(len(near)),(near[:,0],near[:,1])),shape=(count,count)),directed=False)
        else:labels=np.zeros(count,dtype=int)
        for label in np.unique(labels):
            piece=trimesh.Trimesh(mesh.vertices,mesh.faces[labels==label],process=True);own.append(piece)
            parts.append(np.r_[piece.vertices.min(axis=0),piece.vertices.max(axis=0)])
        groups.append((own,colour))
        if called is not None:called.append(str(found.metadata.get("label","")))
    return groups,np.asarray(parts)


def volume(boxes):
    return np.prod(np.maximum(boxes[...,3:]-boxes[...,:3],0),axis=-1)


def polygon_round(points,most=FACETS):
    """A convex polygon of no more than ``most`` sides drawn round points in a plane: its sides lie along the longest sides of their hull. Its corners in order, anticlockwise."""
    from scipy.spatial import ConvexHull
    points=np.asarray(points,dtype=float);ring=points[ConvexHull(points).vertices];edges=np.roll(ring,-1,axis=0)-ring;lengths=np.linalg.norm(edges,axis=1)
    facing=np.arctan2(-edges[:,0],edges[:,1]);chosen=[]
    apart=lambda a,b:abs((a-b+np.pi)%(2*np.pi)-np.pi)
    # The sides the hull has most of come first; one that faces nearly as another already taken says nothing more.
    for index in np.argsort(-lengths):
        if len(chosen)>=most or lengths[index]<.04*lengths.sum():break
        if all(apart(facing[index],other)>np.deg2rad(20) for other in chosen):chosen.append(float(facing[index]))
    # A polygon needs sides facing all round: the widest gap between them is halved until none is wide.
    if not chosen:chosen=[0.]
    while True:
        chosen.sort();gaps=np.diff(chosen+[chosen[0]+2*np.pi]);widest=int(np.argmax(gaps))
        if gaps[widest]<=np.deg2rad(100) or len(chosen)>=max(most,4):break
        chosen.append(chosen[widest]+gaps[widest]/2)
    outward=np.column_stack((np.cos(chosen),np.sin(chosen)));reach=(points @ outward.T).max(axis=0)
    # A square larger than everything, cut back by each side in turn.
    far=4*float(np.abs(points).max())+1;corners=[np.array(v,dtype=float) for v in ((-far,-far),(far,-far),(far,far),(-far,far))]
    for normal,limit in zip(outward,reach):
        cut=[]
        for here,there in zip(corners,corners[1:]+corners[:1]):
            a,b=float(normal @ here)-limit,float(normal @ there)-limit
            if a<=1e-12:cut.append(here)
            if (a<-1e-12 and b>1e-12) or (a>1e-12 and b<-1e-12):cut.append(here+(there-here)*a/(a-b))
        corners=cut
    return np.asarray(corners)


def turned_boxes(piece):
    """Boxes, turned about one axis, that between them hold a piece more closely than the one box round it; None where that one box is close enough.

    Seen along the axis the piece lies within a polygon. Every point of a convex polygon is no farther from its nearest side than the radius of the largest
    circle that fits in it, and the foot of that distance falls on that side: so the boxes that go that deep in from each side hold all of it.
    Each is given as an obstacle is: half sizes, centre, and its turning in degrees.
    """
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    points=np.asarray(piece.vertices,dtype=float);best=None
    for axis in (2,0,1):
        across=[k for k in range(3) if k!=axis];flat=points[:,across];spans=np.ptp(flat,axis=0)
        if spans.min()<PRISM_M:continue
        share=float(ConvexHull(flat).volume/np.prod(spans))
        if share<=LOOSE and (best is None or share<best[0]):best=(share,axis)
    if best is None:return None
    axis=best[1];across=[k for k in range(3) if k!=axis];corners=polygon_round(points[:,across])
    sides=np.roll(corners,-1,axis=0)-corners;lengths=np.linalg.norm(sides,axis=1);kept=lengths>1e-4
    corners,sides,lengths=corners[kept],sides[kept],lengths[kept];along=sides/lengths[:,None];outward=np.column_stack((along[:,1],-along[:,0]))
    # The largest circle that fits: its centre and radius, as far from every side as can be.
    fit=linprog([0,0,-1],A_ub=np.column_stack((outward,np.ones(len(outward)))),b_ub=(outward*corners).sum(axis=1),bounds=[(None,None),(None,None),(0,None)])
    if not fit.success:return None
    deep=float(fit.x[2]);low,high=float(points[:,axis].min()),float(points[:,axis].max());boxes=[]
    for corner,side,length,way,out in zip(corners,sides,lengths,along,outward):
        middle=corner+side/2-out*deep/2;centre=np.zeros(3);centre[across]=middle;centre[axis]=(low+high)/2
        turn=np.zeros((3,3));turn[across,0]=way;turn[axis,2]=1.;turn[:,1]=np.cross(turn[:,2],turn[:,0])
        # Written to a tenth of a millimetre, each half size is a tenth larger, so that the rounding takes nothing off what they hold.
        boxes.append({"size":[round(length/2+1e-4,4),round(deep/2+1e-4,4),round(max((high-low)/2,THIN_M)+1e-4,4)],"position":[round(float(v),4) for v in centre],
                      "rotation_deg":[round(float(v),3) for v in Rotation.from_matrix(turn).as_euler("xyz",degrees=True)]})
    saved=float(np.prod(np.ptp(points,axis=0))*(1-best[0]))
    return {"axis":axis,"corners":corners,"low":low,"high":high,"boxes":boxes,"saved":saved} if saved>=SAVED_M3 else None


def fitted_box(piece):
    """The box that fits a piece most closely, turned as it is, as an obstacle is given; None where the upright box round it is close enough."""
    try:fit=piece.bounding_box_oriented.primitive
    except Exception:return None
    upright=float(np.prod(np.maximum(np.ptp(piece.vertices,axis=0),2*THIN_M)));tight=float(np.prod(np.maximum(fit.extents,2*THIN_M)))
    if tight>.5*upright or upright-tight<SAVED_SMALL_M3:return None
    turn=np.array(fit.transform,dtype=float)
    # The fit may come left-handed, which is no rotation; a box is the same with one of its axes reversed.
    if np.linalg.det(turn[:3,:3])<0:turn[:3,0]=-turn[:3,0]
    return {"boxes":[{"size":[round(float(max(v/2,THIN_M))+1e-4,4) for v in fit.extents],"position":[round(float(v),4) for v in turn[:3,3]],
                      "rotation_deg":[round(float(v),3) for v in Rotation.from_matrix(turn[:3,:3]).as_euler("xyz",degrees=True)]}],"saved":upright-tight}


def within(box,held):
    """Whether a box lies wholly inside the polygon a piece was boxed by, and between its ends."""
    axis=held["axis"];across=[k for k in range(3) if k!=axis]
    if box[axis]<held["low"]-1e-4 or box[3+axis]>held["high"]+1e-4:return False
    corners=held["corners"];sides=np.roll(corners,-1,axis=0)-corners
    for x in (box[across[0]],box[3+across[0]]):
        for y in (box[across[1]],box[3+across[1]]):
            if ((sides[:,0]*(y-corners[:,1])-sides[:,1]*(x-corners[:,0]))<-1e-4).any():return False
    return True


def enclose(boxes,most=MOST_BOXES):
    """Boxes that between them hold all of the given ones, and are no more than a number: those inside others go, then the two whose joining adds least are joined, again and again.

    What a joining adds is counted in the room it takes from a robot (``ARM_M``): two thin rails far apart are not one wall for being thin.
    """
    boxes=np.asarray(boxes,dtype=float).copy()
    thin=(boxes[:,3:]-boxes[:,:3])<2*THIN_M;middle=(boxes[:,:3]+boxes[:,3:])/2
    boxes[:,:3]=np.where(thin,middle-THIN_M,boxes[:,:3]);boxes[:,3:]=np.where(thin,middle+THIN_M,boxes[:,3:])
    # Largest first, so that what lies inside a larger one is found against it.
    boxes=boxes[np.argsort(-volume(boxes))];kept=[]
    for box in boxes:
        if not any((box[:3]>=other[:3]-1e-4).all() and (box[3:]<=other[3:]+1e-4).all() for other in kept):kept.append(box)
    boxes=np.asarray(kept);start=float(volume(boxes).sum())
    while len(boxes)>most:
        low=np.minimum(boxes[:,None,:3],boxes[None,:,:3]);high=np.maximum(boxes[:,None,3:],boxes[None,:,3:])
        kept_off=np.c_[boxes[:,:3]-ARM_M,boxes[:,3:]+ARM_M]
        shared=np.prod(np.maximum(np.minimum(kept_off[:,None,3:],kept_off[None,:,3:])-np.maximum(kept_off[:,None,:3],kept_off[None,:,:3]),0),axis=-1)
        own=volume(kept_off);added=np.prod(high-low+2*ARM_M,axis=-1)-own[:,None]-own[None,:]+shared
        added[np.diag_indices(len(boxes))]=np.inf;a,b=np.unravel_index(np.argmin(added),added.shape)
        joined=np.r_[low[a,b],high[a,b]];rest=np.delete(boxes,[a,b],axis=0)
        # What the join now holds entirely goes with it.
        inside=(rest[:,:3]>=joined[:3]-1e-4).all(axis=1)&(rest[:,3:]<=joined[3:]+1e-4).all(axis=1)
        boxes=np.vstack((rest[~inside],joined))
    return boxes,start


from wormlab.anchor_layout import (
    anchors_on_single_face,
    audit_anchor_layout,
    place_layout,
    project_anchor_to_surface,
    resolve_robot_configs,
    robot_layout_params,
    ray_hit_triangles as _ray_hit,
    resolve_robot_config,
    synthesize_layout,
)


def anchors_on(boxes):
    """A placeholder layout: a grid of anchors on the face of the largest box that takes most of them with room above each."""
    return anchors_on_single_face(
        boxes,
        spacing_m=SPACING_M,
        inset_m=INSET_M,
        room_radius_m=ROOM_RADIUS_M,
        room_height_m=ROOM_HEIGHT_M,
    )


def _t5_material(group_index,piece):
    """Spacecraft material for each sub-piece of the T5 orbital envelope."""
    bmin,bmax=piece.bounds;ext=bmax-bmin
    if group_index==0:
        if (bmax[0]<-.49 or bmin[0]>.49) and bmax[1]<-.28:return dict(MATERIALS["solar_cell"]),True
        return dict(MATERIALS["bus_panel"]),False
    if group_index==36:
        # Bottom (-Z) Ø503 mm infrared camera: outer Kapton gold MLI shroud, matte-black optical barrel, titanium bezel.
        if ext[0]>.56:return dict(MATERIALS["mli_gold"]),True
        if ext[2]>.50:return dict(MATERIALS["baffle_blk"]),True
        return dict(MATERIALS["bezel_ti"]),True
    if group_index==6:
        # Ø500 mm spherical primary mirror at the top of the -Z infrared barrel: keep full smooth CAD mesh.
        if ext[0]>.45 and ext[1]>.45 and bmin[2]>-.40:return dict(MATERIALS["ir_mirror"]),True
        return dict(MATERIALS["graphite"]),False
    if group_index==37:return dict(MATERIALS["radiator"]),True
    if group_index==22:return dict(MATERIALS["thermal_wht"]),False
    if group_index in (1,12,21,33,34):return dict(MATERIALS["mli_gold"]),False
    if group_index==2:return dict(MATERIALS["graphite"]),False
    if group_index in (8,9,17,38):return dict(MATERIALS["alloy"]),False
    if group_index in (23,29,31):return dict(MATERIALS["thermal_wht"]),False
    if group_index in (24,25,32,35):return dict(MATERIALS["optic_dark"]),False
    if group_index in (3,4,7,27,28):return dict(MATERIALS["graphite"]),False
    return dict(MATERIALS["alloy"]),False


def _build_t5(scene,out,ident,name,kind,faces,mass_kg,origin,anchors_mode="multi",robot="default",max_anchors=21):
    """Build the T5 infrared satellite asset in orbital Nadir attitude (-Z facing Earth) with full multi-face capabilities."""
    import trimesh
    from wormlab.assets import _frame
    from wormlab.kinematics import inverse,transform
    r_orbit=np.eye(4);r_orbit[:3,:3]=Rotation.from_euler("x",90,degrees=True).as_matrix()
    groups,_=pieces(scene,transform=r_orbit)
    wing_hinge_origin=np.array([.528,-.360,-.542])
    wing_hinge_rot=_frame([0.,0.,1.],[0.,-1.,0.])
    wing_deployed_inv=inverse(transform(_frame([0.,0.,1.],[1.,0.,0.]),wing_hinge_origin))
    bus_buckets={};wing_buckets={};static_bounds=[];static_meshes=[];total=0
    for g_idx,(own,_) in enumerate(groups):
        for piece in own:
            total+=len(piece.faces);bmin,bmax=piece.bounds
            is_right_wing=bmin[0]>.490 and bmax[1]<-.28
            mat,keep_full=_t5_material(g_idx,piece)
            key=(tuple(mat["color"]),mat["specular"],mat["shininess"],mat["reflectance"])
            if is_right_wing:
                local=piece.copy();local.apply_transform(wing_deployed_inv)
                wing_buckets.setdefault(key,(mat,[]))[1].append((local,True))
            else:
                bus_buckets.setdefault(key,(mat,[]))[1].append((piece,keep_full))
                static_bounds.append(np.r_[bmin,bmax]);static_meshes.append(piece)

    def span(p):return float(np.linalg.norm(p.extents))
    every=[p for _,items in bus_buckets.values() for p,_ in items]
    preserved=[p for _,items in bus_buckets.values() for p,full in items if full or (span(p)>=BROAD_M and len(p.faces)<=SMALL_FACES)]
    tiny=[p for p in every if span(p)<TINY_M and not any(p is q for q in preserved)]
    fixed=12*len(tiny)+sum(len(p.faces) for p in preserved)
    rest=max(total-sum(len(p.faces) for p in tiny)-sum(len(p.faces) for p in preserved),1)

    meshes=[];kept=0
    for idx,(mat,items) in enumerate(bus_buckets.values()):
        cut=[]
        for piece,full in items:
            if full or (span(piece)>=BROAD_M and len(piece.faces)<=SMALL_FACES):
                cut.append(piece);continue
            if span(piece)<TINY_M:
                piece=trimesh.creation.box(extents=np.maximum(piece.extents,1e-4),transform=trimesh.transformations.translation_matrix(piece.bounds.mean(axis=0)))
            else:
                share=max(FLOOR_FACES,round(len(piece.faces)*max(faces-fixed,0)/rest))
                if share<len(piece.faces):
                    try:piece=piece.simplify_quadric_decimation(face_count=share)
                    except Exception:pass
            cut.append(piece)
        merged=trimesh.util.concatenate(cut);kept+=len(merged.faces)
        file=f"meshes/{idx:02d}.stl";_double_sided(merged).export(str(out/file))
        meshes.append({"file":file,**mat})

    wing_meshes=[]
    for w_idx,(mat,items) in enumerate(wing_buckets.values()):
        merged=trimesh.util.concatenate([p for p,_ in items]);kept+=len(merged.faces)
        file=f"meshes/wing_w1_{w_idx:02d}.stl";_double_sided(merged).export(str(out/file))
        wing_meshes.append({"file":file,**mat})

    static_parts=np.asarray(static_bounds);boxes,before=enclose(static_parts,most=54);after=float(volume(boxes).sum())
    tris=trimesh.util.concatenate(static_meshes).triangles

    # 20 anchors spanning all 6 surfaces of T5 with planar zero-torsion 80-100 mm convex-edge bridges for 2.0 CAD arms.
    specs=(
        ("a1","向阳面右",[.22,-1.,-.50],[0,1,0],[0,-1,0],[1,0,0]),
        ("a2","向阳面中",[-.02,-1.,-.36],[0,1,0],[0,-1,0],[0,0,1]),
        ("a3","向阳面上",[.08,-1.,-.06],[0,1,0],[0,-1,0],[0,0,1]),
        ("a4","顶面前侧",[.08,-.28,1.],[0,0,-1],[0,0,1],[0,-1,0]),
        ("a5","顶面右侧",[.37,.04,1.],[0,0,-1],[0,0,1],[1,0,0]),
        ("a6","右侧面上",[1.,.04,-.04],[-1,0,0],[1,0,0],[0,0,1]),
        ("a7","右侧面中",[1.,.24,-.36],[-1,0,0],[1,0,0],[0,1,0]),
        ("a8","右侧面后",[1.,.48,-.64],[-1,0,0],[1,0,0],[0,1,0]),
        ("a9","散热面右",[.36,1.,-.64],[0,-1,0],[0,1,0],[1,0,0]),
        ("a10","散热面中",[.12,1.,-.82],[0,-1,0],[0,1,0],[0,0,-1]),
        ("a11","散热面下",[.10,1.,-1.10],[0,-1,0],[0,1,0],[0,0,-1]),
        ("a12","对地底面后",[.10,.50,-2.],[0,0,1],[0,0,-1],[0,-1,0]),
        ("a13","散热面左上",[-.12,1.,-.64],[0,-1,0],[0,1,0],[-1,0,0]),
        ("a14","背阳面左",[-.36,1.,-.64],[0,-1,0],[0,1,0],[-1,0,0]),
        ("a15","左侧面后",[-1.,.25,-.64],[1,0,0],[-1,0,0],[0,-1,0]),
        ("a16","左侧面中",[-1.,.18,-.34],[1,0,0],[-1,0,0],[0,0,1]),
        ("a17","左侧面上",[-1.,.14,-.03],[1,0,0],[-1,0,0],[0,0,1]),
        ("a18","顶面左侧",[-.35,.14,1.],[0,0,-1],[0,0,1],[1,0,0]),
        ("a19","向阳面左",[-.28,-1.,-.68],[0,1,0],[0,-1,0],[0,0,-1]),
        ("a20","向阳面下",[-.32,-1.,-1.08],[0,1,0],[0,-1,0],[0,0,-1]),
        ("a21","对地底面左",[-.32,-.38,-2.],[0,0,1],[0,0,-1],[0,-1,0]),
    )
    anchors=[]
    for aid,aname,orig,inw,nrm,fwd in specs:
        pt=project_anchor_to_surface(orig,nrm,boxes,tris,ray_origin=orig,inward=inw,max_cavity_m=None)
        if pt is None:raise RuntimeError(f"T5 锚点 {aid} 未命中实体表面")
        anchors.append({"id":aid,"name":aname,"surface_point":[round(float(v),4) for v in pt],"normal":list(nrm),"forward":list(fwd)})

    start_id="a1"
    route=["a2","a3","a4","a5","a6","a7","a8","a9","a10","a11","a12","a11","a10","a13","a14","a15","a16","a17","a18","a4","a3","a2","a1"]
    iface_source="按 T5 整星六个表面结构布局设计：覆盖向阳面板、星箭对接顶面、左右侧板、背阳散热面与对地红外载荷底面共 21 个跨平面锚点，配 2 个工具座与 6 个关键模块探伤测点；真实安装孔位待工程图纸确认"
    holder_rot=_frame([0.,1.,0.],[1.,0.,0.])
    holder_rot_30=holder_rot @ Rotation.from_euler("z",30,degrees=True).as_matrix()
    holders=[
        {"id":"h1","name":"插拔工具座","pose":np.round(transform(holder_rot_30,[-.10,-.74,-.76]),9).tolist(),"tool":"plug"},
        {"id":"h2","name":"抓手工具座","pose":np.round(transform(holder_rot_30,[.06,-.75,-.84]),9).tolist(),"tool":"gripper"},
    ]
    inspections=[
        {"id":"wing_root","name":"太阳翼根部机构","point":[.45,-.37,-.52],"normal":[0.,-1.,0.],"distance_m":.25},
        {"id":"sep_ring","name":"星箭对接环","point":[0.,0.,.03],"normal":[0.,0.,1.],"distance_m":.28},
        {"id":"laser_terminal","name":"星间通信终端","point":[.22,.38,.02],"normal":[0.,0.,1.],"distance_m":.28},
        {"id":"radiator","name":"背阳散热模块","point":[.12,.561,-.78],"normal":[0.,1.,0.],"distance_m":.26},
        {"id":"ir_camera","name":"大口径红外相机","point":[-.06,.032,-1.14],"normal":[0.,0.,-1.],"distance_m":.32},
        {"id":"star_tracker","name":"星敏感器遮光罩","point":[.34,-.241,-1.02],"normal":[0.,-1.,0.],"distance_m":.28},
    ]
    wings=[{
        "id":"w1","name":"右太阳翼",
        "hinge":{"origin":wing_hinge_origin.tolist(),"axis":[0.,0.,1.],"stowed":[0.,-1.,0.]},
        "length_m":1.458,"width_m":1.20,"thickness_m":.015,"mass_kg":2.4,
        "deployed_deg":90.,"spring_nm_per_rad":.65,"damping_nm_s_per_rad":.45,
        "push_along_m":.28,"meshes":wing_meshes,
    }]

    low=np.array([-1.983,-.464,-1.324]);high=np.array([1.983,.644,.280]);size=high-low;centre=np.array([0.,0.,-.55])
    box_parts=[{"name":f"box_{i:02d}","type":"box","size":[round(float(v),4) for v in (box[3:]-box[:3])/2],
                "position":[round(float(v),4) for v in (box[:3]+box[3:])/2],"rotation_deg":[0,0,0],"visible":False} for i,box in enumerate(boxes)]
    shape={
        "status":"measured",
        "source":origin+f"：整星转换至在轨对地姿态（-Z 底面大口径红外镜头朝向地球，+Z 星箭对接面朝天顶，±X 太阳翼展开）；外形网格保留球面红外主镜精确曲面共 {kept} 面，主体避让方盒 {len(boxes)} 个",
        "meshes":meshes,
        "parts":box_parts,
    }
    mass=float(mass_kg) if mass_kg else 520.
    masses={
        "status":"placeholder",
        "source":("质量为导入时给定；" if mass_kg else "质量按同量级红外遥感卫星假设；")+"质心与主惯量按整星包络分布估算，STEP 包络模型不含实测质量特性",
        "mass_kg":mass,"com_m":[0.,.04,-.54],
        "inertia_kg_m2":[round(float(mass*(size[(i+1)%3]**2+size[(i+2)%3]**2)/12),3) for i in range(3)],
    }
    interfaces={
        "status":"placeholder",
        "source":iface_source,
        "anchors":anchors,"start":start_id,"route":route,"holders":holders,"inspections":inspections,"slots":[],"sockets":[],
    }
    moving={
        "status":"placeholder",
        "source":"右太阳翼按包络模型根部铰链（x=0.528 m, y=-0.360 m）分离为可展开活动翼，弹簧刚度、阻尼与卡滞力矩为仿真演示占位值",
        "wings":wings,"objects":[],
    }
    manifest={
        "schema":"wormlab.asset/1","id":ident,"name":name,"class":kind or "infrared",
        "note":"T5 红外遥感卫星包络模型：在轨对地姿态，底面（-Z）为 Ø503 mm 大口径红外相机与镀金主镜，两侧为砷化镓太阳翼（右翼支持释放与卡滞辅助展开），六个表面布设 21 个跨平面锚点、2 个工具座及 6 处关键模块巡检探伤点。",
        "camera":{"lookat":[0.,-.05,-.56],"distance":4.3,"azimuth":56,"elevation":16},
        "files":{"shape":"shape.json","mass":"mass.json","interfaces":"interfaces.json","moving":"moving.json"},
    }
    for file,content in (("manifest.json",manifest),("shape.json",shape),("mass.json",masses),("interfaces.json",interfaces),("moving.json",moving)):
        (out/file).write_text(json.dumps(content,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    cfg=resolve_robot_config(robot)
    if anchors_mode=="single" or not audit_anchor_layout(out,configs=cfg,check_plans=False)["passed"]:
        wing_tpl=[{**w,"hinge":transform(wing_hinge_rot,wing_hinge_origin).tolist()} for w in wings]
        laid=synthesize_layout(boxes,tris=tris,config=cfg,parts=box_parts,scene_template={"holders":holders,"inspections":inspections,"wings":wing_tpl},
                               mode=anchors_mode,max_anchors=max_anchors,verify_corridor=True)
        robot_label=cfg.raw.get("name",cfg.path.stem)
        interfaces["anchors"]=laid["anchors"];interfaces["start"]=laid["start"];interfaces["route"]=laid["route"]
        interfaces["source"]=f"按 T5 在轨姿态与 {robot_label}（臂展 {laid['params']['reach_m']*1000:.0f} mm）自动重排 {len(laid['surfaces'])} 个结构方向共 {len(laid['anchors'])} 个锚点，配 2 个工具座与 6 个关键模块探伤测点；真实安装孔位待工程图纸确认"
        (out/"interfaces.json").write_text(json.dumps(interfaces,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return {"asset":str(out),"profile":"t5_orbital","size_m":[round(float(v),3) for v in size],"faces_in_model":total,"faces_drawn":kept,
            "mesh_files":len(meshes)+len(wing_meshes),"pieces":len(static_bounds),"boxes":len(boxes),
            "box_volume_before_joining_m3":round(before,3),"box_volume_m3":round(after,3),
            "anchors":len(interfaces["anchors"]),"wings":len(wings),"inspections":len(inspections),"robot":cfg.path.stem}


def build(source,out,ident,name,kind,faces,mass_kg,tolerance_mm,profile="auto",anchors_mode="multi",robot="default",max_anchors=20,scale=1.,credit="",place="",anchors_at=None):
    """Turn a model into the four files of an asset. A STEP file is a customer's CAD model; a GLB file is a model as published, drawn in its own colours.

    ``scale`` multiplies a GLB model's size, for one that was not made to scale; ``credit`` says where the model is from and under what terms.
    ``place`` is the environment the asset is in by default (``wormlab.environment``); left empty, it is a spacecraft in orbit.
    ``anchors_at`` is a list of places a person has pointed out for the anchors (``anchor_layout.place_layout``): they are laid there and nowhere else.
    """
    if place:
        from wormlab import environment
        environment.load(place)
    import trimesh
    source=Path(source);out=Path(out);(out/"meshes").mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    origin=f"由 {source.name} 导出（SHA-256 {digest}）"
    published=source.suffix.lower()==".glb";turned=None
    if published:
        from ._asset_read_glb import UPRIGHT,read
        if not np.isfinite(scale) or scale<=0:raise ValueError("缩放倍数须为有限正数")
        scene,read_as=read(source);turned=np.diag([scale,scale,scale,1.]) @ UPRIGHT
        origin+="".join(("；"+credit if credit else "",f"；已解开 {'、'.join(read_as['packing'])}" if read_as["packing"] else "",
                         f"；尺寸乘以 {scale:g}" if scale!=1 else "；尺寸按文件所载",f"；{read_as['pictured']} 处表面带贴图，贴图不带入，按各面在贴图上的颜色归并成 {read_as['painted']} 种颜色绘制" if read_as["pictured"] else "",
                         f"；其中 {read_as['misplaced']} 处的贴图是放错位置的法线图，改按材质底色绘制" if read_as["misplaced"] else ""))
    else:
        import cascadio
        with tempfile.TemporaryDirectory() as folder:
            converted=Path(folder)/"model.glb";cascadio.step_to_glb(str(source),str(converted),tol_linear=tolerance_mm,tol_angular=.5)
            scene=trimesh.load(str(converted))
    for old in (out/"meshes").glob("*.stl"):old.unlink()
    if not published and (profile=="t5" or (profile=="auto" and digest==T5_SHA256_PREFIX)):
        return _build_t5(scene,out,ident,name,kind,faces,mass_kg,origin,anchors_mode,robot,max(max_anchors,21))
    labels=[];groups,parts=pieces(scene,turned,labels);every=[piece for own,_ in groups for piece in own];total=sum(len(piece.faces) for piece in every)
    # Of a published model, which pieces are structure an anchor might sit on; of a CAD envelope nothing says, and all of it is.
    def borne(by_name):return np.concatenate([np.full(len(own),not published or bears_anchors(label,colour,by_name)) for (own,colour),label in zip(groups,labels)]) if groups else np.zeros(0,dtype=bool)
    covers=np.array([float(piece.area) for piece in every]);bearing=borne(True)
    # A model whose names would leave next to nothing to stand on has names that say nothing of what a part is, the whole craft under one of them: its colours are gone by alone.
    if covers[bearing].sum()<.15*covers.sum():bearing=borne(False)
    if not bearing.any():bearing[:]=True
    def span(piece):return float(np.linalg.norm(piece.extents))
    tiny=[piece for piece in every if span(piece)<TINY_M];whole=[piece for piece in every if span(piece)>=BROAD_M and len(piece.faces)<=SMALL_FACES]
    fixed=12*len(tiny)+sum(len(piece.faces) for piece in whole);rest=max(total-sum(len(piece.faces) for piece in tiny)-sum(len(piece.faces) for piece in whole),1)
    meshes=[];kept=0
    for index,(own,colour) in enumerate(groups):
        cut=[]
        for piece in own:
            if span(piece)<TINY_M:piece=trimesh.creation.box(extents=np.maximum(piece.extents,1e-4),transform=trimesh.transformations.translation_matrix(piece.bounds.mean(axis=0)))
            elif not (span(piece)>=BROAD_M and len(piece.faces)<=SMALL_FACES):
                share=max(FLOOR_FACES,round(len(piece.faces)*max(faces-fixed,0)/rest))
                if share<len(piece.faces):
                    try:piece=piece.simplify_quadric_decimation(face_count=share)
                    except Exception:pass
            cut.append(piece)
        mesh=trimesh.util.concatenate(cut)
        # Faces with no area, as a model's guide lines are, cannot be drawn and are left out; the boxes round them are kept, on the safe side.
        if float(mesh.area)<1e-6:continue
        kept+=len(mesh.faces)
        file=f"meshes/{index:02d}.stl";_double_sided(mesh).export(str(out/file))
        # A CAD model's colours are layers, and are given the finish each stands for; a published model is drawn in the colours it came in.
        meshes.append({"file":file,**({"color":[round(float(v),3) for v in colour],"specular":.55,"shininess":.6,"reflectance":.05} if published else spacecraft_material(colour))})
    # A large piece that its own box holds loosely, as a wall that runs aslant does, is boxed by turned boxes along its outline: those that save most, while they last.
    closer={index:held for index,held in ((index,turned_boxes(piece)) for index,piece in enumerate(every) if span(piece)>=BROAD_M) if held is not None}
    for index in sorted(closer,key=lambda index:-closer[index]["saved"]):
        if sum(len(closer[kept]["boxes"]) for kept in closer if closer[kept].get("taken"))+len(closer[index]["boxes"])<=MOST_TURNED:closer[index]["taken"]=True
    closer={index:held for index,held in closer.items() if held.get("taken")}
    # What lies wholly inside the outline of such a piece is held by its boxes already.
    inside={index for index in range(len(parts)) if index not in closer and any("corners" in held and within(parts[index],held) for held in closer.values())}
    # Of the rest, a piece its upright box holds loosely, as a plate lying on a slanted wall, is held by its own box turned to fit it, while turned boxes last.
    fitted={index:held for index,held in ((index,fitted_box(piece)) for index,piece in enumerate(every) if index not in closer and index not in inside) if held is not None}
    for index in sorted(fitted,key=lambda index:-fitted[index]["saved"]):
        if sum(len(held["boxes"]) for held in closer.values())<MOST_TURNED:closer[index]=fitted[index]
    upright=np.array([index not in closer and index not in inside for index in range(len(parts))])
    spent=sum(len(held["boxes"]) for held in closer.values());left=MOST_BOXES-spent
    # Structure and what is not structure are boxed apart, so that a box says which it holds: the layout lays no anchor on a box named for a panel.
    if bearing[upright].all() or not upright.any():boxes,before=enclose(parts[upright],most=left) if upright.any() else (np.zeros((0,6)),0.);named=["box"]*len(boxes)
    else:
        room=max(4,min(left-8,round(left*bearing[upright].mean())))
        firm,before=enclose(parts[upright&bearing],most=room);other,more=enclose(parts[upright&~bearing],most=left-min(room,len(firm)))
        boxes=np.vstack((firm,other));before+=more;named=["box"]*len(firm)+["panel"]*len(other)
    low=parts[:,:3].min(axis=0);high=parts[:,3:].max(axis=0);size=high-low;centre=(low+high)/2
    box_parts=[{"name":f"{kind_}_{i:02d}","type":"box","size":[round(float(v),4) for v in (box[3:]-box[:3])/2],"position":[round(float(v),4) for v in (box[:3]+box[3:])/2],"rotation_deg":[0,0,0],"visible":False} for i,(box,kind_) in enumerate(zip(boxes,named))]
    for index,held in closer.items():
        box_parts+=[{"name":f"{'box' if bearing[index] else 'panel'}_{len(box_parts)+i:02d}","type":"box",**box,"visible":False} for i,box in enumerate(held["boxes"])]
        before+=float(volume(parts[index]))
    # The boxes as the layout takes them: each as the upright box round it.
    from wormlab.anchor_layout import parts_to_boxes
    boxes=parts_to_boxes(box_parts);after=float(sum(8*np.prod(part["size"]) for part in box_parts))
    # A customer's CAD model is the spacecraft as it was designed. A model published for showing is a likeness: its size was not checked against the thing itself.
    shape={"status":"placeholder" if published else "measured",
           "source":origin+("；公开模型用于展示，尺寸未与实物核对；" if published else "：")+f"外形网格共 {total} 个面，画出 {kept} 个；避让用的 {len(boxes)} 个方盒包住模型的每一块，只会多占不会少占"+(f"；其中 {spent} 个按 {len(closer)} 块斜置部件的轮廓转置摆放" if closer else ""),
           "meshes":meshes,"parts":box_parts}
    mass=float(mass_kg) if mass_kg else 500.
    masses={"status":"placeholder","source":("质量为导入时给定；" if mass_kg else "质量为假设；")+"质心取外形包围盒中心，惯量按同尺寸匀质长方体计算，模型文件里没有质量特性",
            "mass_kg":mass,"com_m":[round(float(v),4) for v in centre],"inertia_kg_m2":[round(float(mass*(size[(i+1)%3]**2+size[(i+2)%3]**2)/12),3) for i in range(3)]}
    cfg=resolve_robot_config(robot.split(",")[0])
    # An anchor has to come down on the surface of something that bears one.
    firm_pieces=[piece for piece,bears in zip(every,bearing) if bears]
    tris=trimesh.util.concatenate(firm_pieces).triangles if firm_pieces else None
    robot_label=cfg.raw.get("name",cfg.path.stem)
    if anchors_at:
        # Where a person points is theirs to choose, on whatever part of the model it is.
        robots=[one for _,one in resolve_robot_configs(robot.split(","))]
        laid=place_layout(anchors_at,tris=trimesh.util.concatenate(every).triangles,config=robots,parts=box_parts)
        told=(f"假设：模型文件不含锚点，{len(laid['anchors'])} 处锚点的位置由人指定，落到模型表面后按 "+"、".join(f"{one.raw.get('name',one.path.stem)}（臂展 {robot_layout_params(one)['reach_m']*1000:.0f} mm）" for one in robots)
              +"逐步校核 80 mm 对接通道，真实孔位未知")
    else:
        laid=synthesize_layout(boxes,tris=tris,config=cfg,parts=box_parts,mode=anchors_mode,max_anchors=max_anchors,verify_corridor=True)
        told=(f"假设：模型文件不含锚点，按 {robot_label}（臂展 {laid['params']['reach_m']*1000:.0f} mm）在 {len(laid['surfaces'])} 个结构方向（{', '.join(laid['surfaces'])}）自动布设并经 80 mm 对接通道校核，真实孔位未知"
              +("" if bearing.all() else f"；按部件名称与颜色避开了太阳电池、光学与天线等不承力的部件（{int((~bearing).sum())} 块）"))
    interfaces={"status":"placeholder","source":told,
                "anchors":laid["anchors"],"start":laid["start"],"route":laid["route"]}
    moving={"status":"placeholder","source":"包络模型没有活动部件的信息；太阳翼等按模型里的位置当作固定外形","wings":[],"objects":[]}
    reach=float(np.linalg.norm(size))
    manifest={"schema":"wormlab.asset/1","id":ident,"name":name,"class":kind,"note":f"由{'公开发布的三维模型' if published else '客户提供的包络模型'}导入：外形与避让范围取自模型，约 {size[0]:.1f} × {size[1]:.1f} × {size[2]:.1f} m；锚点、质量和活动部件仍是占位。",
              "camera":{"lookat":[round(float(v),3) for v in centre],"distance":round(min(9.,1.5*reach),2),"azimuth":130,"elevation":-25},
              **({"environment":place} if place else {}),
              "files":{"shape":"shape.json","mass":"mass.json","interfaces":"interfaces.json","moving":"moving.json"}}
    for file,content in (("manifest.json",manifest),("shape.json",shape),("mass.json",masses),("interfaces.json",interfaces),("moving.json",moving)):
        (out/file).write_text(json.dumps(content,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return {"asset":str(out),"size_m":[round(float(v),3) for v in size],"faces_in_model":total,"faces_drawn":kept,"mesh_files":len(meshes),"pieces":len(parts),"boxes":len(boxes),
            "box_volume_before_joining_m3":round(before,3),"box_volume_m3":round(after,3),"anchors":len(laid["anchors"]),"surfaces":laid["surfaces"],"anchor_mode":laid["mode_used"],"robot":cfg.path.stem}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=tr("把航天器的 STEP 模型或公开发布的 GLB 模型导入成资产"))
    parser.add_argument("source");parser.add_argument("--id",required=True);parser.add_argument("--name",required=True)
    parser.add_argument("--class",dest="kind",default="");parser.add_argument("--out",help=tr("资产文件夹，默认 assets/imported/<id>（不进仓库）"))
    parser.add_argument("--faces",type=int,default=30000,help=tr("画出来的面数上限，默认 30000"));parser.add_argument("--mass-kg",type=float,default=0.)
    parser.add_argument("--tolerance-mm",type=float,default=2.,help=tr("曲面离散的弦高，毫米"))
    parser.add_argument("--profile",choices=("auto","generic","t5"),default="auto",help=tr("按整星工程布局生成，默认按模型自动匹配"))
    parser.add_argument("--anchors",choices=("multi","single"),default="multi",help=tr("未知包络的锚点布设方式：跨多表面（默认）或最大单平面"))
    parser.add_argument("--robot",default="default",help=tr("锚点布设与通道校核所用的机器人型号 ID 或配置路径"))
    parser.add_argument("--max-anchors",type=int,default=20,help=tr("未知包络自动布设的锚点数量上限（默认 20）"))
    parser.add_argument("--scale",type=float,default=1.,help=tr("GLB 模型的尺寸倍数，模型不是按实际尺寸做的时候用（默认 1）"))
    parser.add_argument("--credit",default="",help=tr("GLB 模型的来源与许可，写入资产的来源说明"))
    parser.add_argument("--environment",default="",help=tr("资产默认所在的环境 ID（如 orbit、moon），不给时按航天器在轨处理"))
    parser.add_argument("--anchors-at",default="",help=tr("人工指定锚点位置的 JSON 文件：一个列表，每项给 near（大致位置，米）、normal（表面朝向），可加 name 与 forward"))
    args=parser.parse_args()
    report=build(args.source,args.out or ROOT/"assets"/"imported"/args.id,args.id,args.name,args.kind,args.faces,args.mass_kg,args.tolerance_mm,args.profile,args.anchors,args.robot,args.max_anchors,args.scale,args.credit,args.environment,
                 json.loads(Path(args.anchors_at).read_text(encoding="utf-8")) if args.anchors_at else None)
    from wormlab.assets import load_asset,scene_from_asset
    scene=scene_from_asset(load_asset(report["asset"]),config=resolve_robot_config(args.robot.split(",")[0]));report["start_pose_found"]=True;report["obstacles"]=len(scene.obstacles)
    print(json.dumps(report,ensure_ascii=False,indent=2))
