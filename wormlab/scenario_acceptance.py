"""Execute complete named tasks; validate two complete loops without a reset."""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from .config import ROOT
from .controller import Controller
from .kinematics import pose_error
from .recording import Recorder,export_npz,validate_episode
from .rendering import View
from .routes import RouteRunner
from .scenarios import load_scene
from .report_font import caption_font


def run_scene(path):
    from pathlib import Path
    path=Path(path)
    font=caption_font(17)
    scene=load_scene(path);c=Controller(scene=scene);runner=RouteRunner(c,loop=scene.loop)
    required=2 if scene.loop else 1
    output=ROOT/"outputs"/"scenarios"/scene.id;output.mkdir(parents=True,exist_ok=True)
    view=View(c.physics,960,640)
    recorder=Recorder(c.config,task=f"验收：{scene.name}",output=output/"episode",replace=True)
    c.scene.save(recorder.path/"scene.json")
    frames=[];last=-1.;plans=[];started=time.perf_counter();closed=False
    last_eye=None;last_overview=None;eye_ends=set();display_saved=False
    camera_stats={"raw_frames":0,"model_warning_frames":0,"replaced_frames":0,"near_clip_min_m":None,"near_clip_max_m":None}
    runner.start()
    def capture(force=False):
        nonlocal last,last_eye,last_overview
        if closed or c.physics.data.time<=last+1e-9 or (not force and c.physics.data.time-last<.499):return
        pixels=view.render();eye=view.render_first_person(c.free_end)
        camera=view.first_person_calibration(c.free_end)
        camera_stats["raw_frames"]+=camera["render_policy"]=="raw_unmasked"
        camera_stats["model_warning_frames"]+=camera.get("geometry_overlap",False)
        camera_stats["replaced_frames"]+=camera.get("image_replaced",False)
        value=camera["near_clip_m"]
        camera_stats["near_clip_min_m"]=value if camera_stats["near_clip_min_m"] is None else min(camera_stats["near_clip_min_m"],value)
        camera_stats["near_clip_max_m"]=value if camera_stats["near_clip_max_m"] is None else max(camera_stats["near_clip_max_m"],value)
        recorder.capture(c.snapshot(),pixels,view.calibration(),eye,camera)
        eye_ends.add(c.free_end);last_eye=eye;last_overview=pixels;last=float(c.physics.data.time)
        frame=Image.fromarray(pixels).resize((720,480));draw=ImageDraw.Draw(frame)
        draw.rectangle((0,0,720,37),fill=(16,27,35))
        draw.text((10,7),f"{scene.name} | 支撑 {c.support} / 活动 {c.free_end} | {c.physics.data.time:.1f}s",font=font,fill=(216,235,230))
        frames.append(frame)
    try:
        capture()
        while runner.active and runner.cycles<required:
            if time.perf_counter()-started>600:
                runner.fail("单场景验收超过 600 秒预算");break
            if runner.needs_plan:
                job=runner.request()
                if job:
                    result=c.plan_target();plans.append({"kind":job["kind"],"anchor_id":job.get("anchor_id"),"success":result.success,"method":result.method,"planning_seconds":result.elapsed_s,"diagnostics":result.diagnostics})
                    runner.accept(result)
            if not runner.active:break
            c.step(25);runner.update();capture()
            if scene.prop and runner.stage=="display" and not display_saved:
                saved=(view.camera.lookat.copy(),view.camera.distance,view.camera.azimuth,view.camera.elevation)
                view.camera.lookat[:]=c.physics.prop_pose()[:3,3];view.camera.distance=1.55;view.camera.azimuth=75;view.camera.elevation=-8
                Image.fromarray(view.render()).save(output/"logo_closeup.png")
                view.camera.lookat[:],view.camera.distance,view.camera.azimuth,view.camera.elevation=saved
                Image.fromarray(view.render()).save(output/"prop_raised.png");display_saved=True
            if runner.cycles>=1 and not closed:
                # Save one full visual cycle; validate the second cycle
                # continuously using the same evolving physics state.
                capture(force=True)
                recorder.close(c.events,outcome="first_cycle_simulation_success")
                closed=True
        success=runner.failure is None and runner.cycles>=required and c.phase=="IDLE"
        if not closed:
            capture(force=True);recorder.close(c.events,outcome="simulation_success" if success else "simulation_failure");closed=True
        validation=validate_episode(recorder.path)
        if validation["success"]:export_npz(recorder.path)
        overview=view.render();eye=view.render_first_person(c.free_end)
        Image.fromarray(overview).save(output/"overview.png");Image.fromarray(eye).save(output/"first_person.png")
        if frames:
            frames[0].save(output/"preview.gif",save_all=True,append_images=frames[1:],duration=100,loop=0)
        errors=[r["position_error_m"]*1000 for r in runner.completed_legs]
        dock_legs=[r for r in runner.completed_legs if r["kind"]=="dock"]
        seated_legs=[r for r in runner.completed_legs if r['kind']=='handoff_existing']
        grasp_legs=[r for r in runner.completed_legs if r["kind"]=="grasp"]
        docking={"strategy":"80mm_normal_standoff_or_verified_seated_handoff","prealigned_legs":sum(r.get("prealigned",False) for r in dock_legs),"dock_legs":len(dock_legs),"feedback_gate_events":sum(e["kind"]=="docking_prealigned" and e.get("target_kind","anchor")=="anchor" for e in c.events),"max_actual_lateral_error_mm":max((r.get("max_lateral_error_m",0)*1000 for r in dock_legs),default=0),'already_seated_handoffs':len(seated_legs),'seated_handoff_events':sum(e['kind']=='docking_already_aligned' for e in c.events),"prealigned_grasps":sum(r.get("prealigned",False) for r in grasp_legs),"grasp_legs":len(grasp_legs),"grasp_feedback_events":sum(e["kind"]=="docking_prealigned" and e.get("target_kind")=="prop" for e in c.events)}
        docking["success"]=bool(dock_legs and docking["prealigned_legs"]==len(dock_legs)==docking["feedback_gate_events"] and docking["max_actual_lateral_error_mm"]<=1.5 and docking['already_seated_handoffs']==docking['seated_handoff_events'] and len(dock_legs)+len(seated_legs)==sum(e['kind']=='support_transferred' for e in c.events))
        result={"id":scene.id,"name":scene.name,"success":bool(success and validation["success"] and eye_ends=={"A","B"} and validation["raw_first_person_images"]==validation["first_person_images"] and validation["replaced_first_person_images"]==0 and validation["occluded_first_person_images"]==0),
                "required_cycles":required,"completed_cycles":runner.cycles,"final_phase":c.phase,"failure":runner.failure,
                "sim_seconds":float(c.physics.data.time),"wall_seconds":time.perf_counter()-started,
                "completed_legs":len(runner.completed_legs),"support_transfers":sum(e["kind"]=="support_transferred" for e in c.events),
                "max_position_error_mm":max(errors) if errors else None,
                "max_orientation_error_deg":max(float(np.rad2deg(r["orientation_error_rad"])) for r in runner.completed_legs) if errors else None,
                "rrt_plans":sum("RRT" in p["method"] for p in plans),"plans":plans,"episode":str(recorder.path),"recording":validation,
                "first_person_ends":sorted(eye_ends),"prop_raised":any(e["kind"]=="prop_raised" for e in c.events),
                "prop_raised_count":sum(e["kind"]=="prop_raised" for e in c.events),"prop_placed_count":sum(e["kind"]=="prop_placed" for e in c.events),
                "final_anchor":c.anchor_ids[c.support],"prop_released":c.prop_held is None,
                "camera_safety":camera_stats,
                "docking":docking,
                "media_directory":str(output),"scene_sha256":hashlib.sha256(json.dumps(c.scene.to_dict(),sort_keys=True).encode()).hexdigest()}
        result["success"]=bool(result["success"] and docking["success"])
        if scene.prop:
            result["prop_final_position_error_mm"],result["prop_final_orientation_error_rad"]=pose_error(c.physics.prop_pose(),np.asarray(scene.prop["board_pose"]))
            result["prop_final_position_error_mm"]*=1000
            result["success"]=bool(result["success"] and result["prop_raised_count"]>=required and result["prop_placed_count"]>=required and result["prop_released"] and result["final_anchor"]==scene.start_anchor and docking["prealigned_grasps"]==docking["grasp_legs"]==docking["grasp_feedback_events"]>=required)
        (output/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        print(f"Scene {scene.id}: {'PASS' if result['success'] else 'FAIL'}; cycles={runner.cycles}, legs={len(runner.completed_legs)}, RRT={result['rrt_plans']}",flush=True)
    finally:
        if not recorder.closed:recorder.close(c.events,outcome="interrupted")
        view.close()
    return result


def run_scenarios(workers=None):
    """Independent physics/rendering processes, with deterministic result order."""
    import os,multiprocessing
    from concurrent.futures import ProcessPoolExecutor,as_completed
    paths=sorted((ROOT/"scenes").glob("*.json"))
    workers=max(1,min(int(os.environ.get("WORMLAB_ACCEPTANCE_WORKERS","3")) if workers is None else int(workers),len(paths)))
    if workers==1:return [run_scene(path) for path in paths]
    results={}
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        schedule=sorted(paths,key=lambda path:(not path.name.startswith('04_'),path.name))
        futures={pool.submit(run_scene,str(path)):path for path in schedule}
        for future in as_completed(futures):results[futures[future]]=future.result()
    return [results[path] for path in paths]
