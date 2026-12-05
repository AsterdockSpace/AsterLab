"""Verify actual rendered target features during A/B docking and micro motions."""
from __future__ import annotations

import json
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from .config import ROOT
from .controller import Controller
from .kinematics import pose_error
from .rendering import View
from .scenarios import load_scene
from .report_font import caption_font


def observe(c,view,end,anchor_id,label,output):
    rgb=view.render_first_person(end);cal=view.first_person_calibration(end)
    segmentation=view.first_person_segmentation(end)
    index=next(i for i,a in enumerate(c.scene.anchors) if a.id==anchor_id)
    features=[]
    for feature in range(3):
        gid=c.physics.model.geom(f"dock_feature_{index}_{feature}").id
        y,x=np.where((segmentation[:,:,0]==gid)&(segmentation[:,:,1]==mujoco.mjtObj.mjOBJ_GEOM))
        features.append({"pixels":len(x),"center_px":[float(x.mean()),float(y.mean())] if len(x) else None})
    filename=f"{end}_{label}.png";Image.fromarray(rgb).save(output/filename)
    return {"end":end,"anchor_id":anchor_id,"label":label,"image":filename,"features":features,"all_features_visible":all(f["pixels"]>=3 for f in features),"raw_unmasked":cal["frame_valid"] and not cal["image_replaced"],"geometry_overlap":cal["geometry_overlap"],"sim_time_s":float(c.physics.data.time)}


def run():
    output=ROOT/"outputs/docking_camera";output.mkdir(parents=True,exist_ok=True)
    c=Controller(scene=load_scene(ROOT/"scenes/01_ground.json"));view=View(c.physics,640,480)
    observations=[];approach=[];success=False
    try:
        for aid in ("g1","g2"):
            end=c.free_end;station=c.scene.anchor(aid);base=station.mate(end)
            def drive(target,label,inspect_approach=False):
                c.set_target(target);result=c.plan_target()
                if not result.success:raise RuntimeError(result.message)
                c.execute(result);last=-1
                for _ in range(15000):
                    c.step(25)
                    if inspect_approach and c.physics.data.time-last>.2:
                        p,r=pose_error(c.physics.tcp(end),base)
                        if p<.12:
                            row=observe(c,view,end,aid,f"approach_{len(approach):03}",output)
                            row.update(position_error_m=p,orientation_error_rad=r);approach.append(row)
                            if not row["all_features_visible"]:raise RuntimeError("target features lost during prealigned final approach")
                        last=float(c.physics.data.time)
                    if c.phase!="MOVING":break
                if c.phase!="IDLE":raise RuntimeError(c.message)
                row=observe(c,view,end,aid,label,output);observations.append(row)
                if not row["all_features_visible"] or not row["raw_unmasked"]:raise RuntimeError(f"{end}/{label}: target features lost")
            standoff=base.copy();standoff[:3,3]+=.08*station.pose[:3,2]
            drive(standoff,"standoff")
            drive(base,"aligned",True)
            for label,dx,dy in (("x_plus",.001,0),("x_minus",-.001,0),("y_plus",0,.001),("y_minus",0,-.001)):
                target=base.copy();target[:3,3]+=station.pose[:3,:3] @ np.array([dx,dy,0]);drive(target,label)
            drive(base,"prelock")
            c.request_transfer(aid)
            # The controller ends a handover itself, by completing it or by stopping on a timeout.
            while c.phase=="TRANSFER":c.step(5)
            if c.phase!="IDLE":raise RuntimeError("support handoff failed")
            row=observe(c,view,end,aid,"locked",output);observations.append(row)
            if not row["all_features_visible"]:raise RuntimeError("target not visible after lock")
        shifts={}
        for end in ("A","B"):
            plus=next(r for r in observations if r["end"]==end and r["label"]=="x_plus")
            minus=next(r for r in observations if r["end"]==end and r["label"]=="x_minus")
            shift=np.mean([b["center_px"][0]-a["center_px"][0] for a,b in zip(plus["features"],minus["features"])])
            shifts[end]=float(shift)
            if shift<2:raise RuntimeError("rendered target does not respond to 1 mm micro adjustment")
        success=True
        result={"success":True,"actual_physics":True,"ends_tested":["A","B"],"approach_strategy":"prealign_80mm_along_surface_normal_then_close","observations":observations,"approach":approach,"pixel_shift_for_2mm_lateral_motion":shifts,"frame_policy":"raw_unmasked","calibration_status":"geometry_proposal_not_real_camera_calibration"}
        font=caption_font(17)
        selected=[r for end in ("B","A") for label in ("standoff","aligned","x_plus","locked") for r in observations if r["end"]==end and r["label"]==label]
        sheet=Image.new("RGB",(4*480,2*355),"#17232d");draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(selected):
            x=(i%4)*480;y=(i//4)*355;sheet.paste(Image.open(output/row["image"]),(x,y+30))
            label={"standoff":"预对准·距锚点80mm","aligned":"到达对接位","x_plus":"X方向微调+1mm","locked":"锁定后"}[row["label"]]
            draw.text((x+8,y+5),f"{row['end']} · {label} · 三特征可见",font=font,fill="white")
        sheet.save(output/"docking_contact_sheet.png")
    except Exception as exc:
        result={"success":False,"error":str(exc),"observations":observations,"approach":approach}
    finally:view.close()
    (output/"verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Docking camera:","PASS" if success else "FAIL",flush=True)
    return result


if __name__=="__main__":
    raise SystemExit(0 if run()["success"] else 1)
