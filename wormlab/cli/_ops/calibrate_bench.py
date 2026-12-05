"""Calibrate a simulated bench whose anchors stand off the drawing, and try the result.

    ./.venv/bin/python tools/calibrate_bench.py
    ./.venv/bin/python tools/calibrate_bench.py --base ground_rectangle --seed 3

A bench is made from a built-in scene: the drawing, and the world with every
anchor but the first moved off it by amounts drawn from the seed. Then:

1. the planner is asked to walk the route on the drawing, and refuses: the
   anchors are not surveyed;
2. the scripted operator takes the robot round the route by hand with the
   docking assist on, seating each end on the anchor it sees; every handover
   measures where its anchor stands, and the last one closes the loop;
3. the anchors are placed where the measurements agree best, and the scene
   that comes of it is written to outputs/calibration/<bench>/scene.json.
   It is a cautious scene: all the space that neither the robot's body
   passed through nor its range sensor looked through on the way round is
   closed to the robot, and the clearance is doubled for the first run;
4. on that scene the planner walks the same route, in the world as it stands.

Across the bench hangs a beam the drawing knows nothing of (leave it out
with --no-beam). The hand goes round under it. To show what closing the
unseen space is for, the planner is also sent round the same scene with
that space opened again, as if someone had vouched for it without looking.

The report, outputs/calibration/<bench>/report.json, says how far the
anchors were placed from where they really stand, which only a simulation
can know. The operator is a script, not a person, the range sensor is a
stand-in read off the simulation, and the scene written is for a person to
look over: it is not put in the place of any scene.

Whether the robot will carry a range sensor at all is not settled. With
--no-range-sensor the hand lap is made without one: only where the arm
itself passed counts as looked at.
"""
from __future__ import annotations

import argparse
import json

from wormlab.cli import ROOT
from wormlab.i18n import tr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="ground_rectangle", help=tr("实验台图纸：scenes/benches 下的名称、内置场景名或场景文件路径"))
    parser.add_argument("--seed", type=int, default=0, help=tr("实验台偏差的随机种子"))
    parser.add_argument("--no-beam", action="store_true", help=tr("实验台上不挂图纸里没有的横梁"))
    parser.add_argument("--no-range-sensor", action="store_true", help=tr("末端没有测距：只有机械臂自己经过的地方算看过，结果另写到 <实验台>_no_range_sensor"))
    args = parser.parse_args(argv)

    import numpy as np
    from wormlab import calibration, space
    from wormlab.intent import Refused
    from wormlab.kinematics import pose_error
    from wormlab.skills import Runner, make

    drawing, world, off = calibration.bench(args.base, args.seed, beam=not args.no_beam)
    out=ROOT/"outputs"/"calibration"/(world.id+("_no_range_sensor" if args.no_range_sensor else ""));out.mkdir(parents=True,exist_ok=True)
    drawn={anchor.id:pose_error(anchor.pose,world.anchor(anchor.id).pose) for anchor in drawing.anchors}
    report={"schema":calibration.SCHEMA,"bench":{"base":args.base,"seed":args.seed,"ranges":calibration.RANGES,"off_drawing":{anchor:{"position_mm":round(apart*1000,3),"angle_deg":round(float(np.rad2deg(askew)),3)} for anchor,(apart,askew) in drawn.items()}},
            "operator":{"kind":"scripted","assist":True,"sighting":calibration.SIGHTING}}
    c=calibration.stand(drawing,world);route=list(drawing.route)
    if args.no_range_sensor:c.config.raw.pop("range_sensor",None)
    # 1. On the drawing the planner does not set out.
    try:Runner(c,make("walk",{"route":route})).start();report["planner_on_drawing"]={"refused":False,"reason":None}
    except Refused as refusal:report["planner_on_drawing"]={"refused":True,"reason":str(refusal)}
    print("图纸上规划器："+("拒绝 — "+str(report["planner_on_drawing"]["reason"]) if report["planner_on_drawing"]["refused"] else "没有拒绝"),flush=True)
    c.reset()
    # 2. Round by hand, keeping what is learned of the space on the way.
    grid=space.around(drawing,c.config);c.watch_space(grid)
    legs=calibration.walk_by_hand(c,world,route,seed=args.seed);report["by_hand"]=legs
    for leg in legs:print(f"手动 → {leg['anchor']}  {'标定' if leg['survey'] else '对接'}  {'成功' if leg['docked'] else '失败'}  {leg['seconds']:.0f} s",flush=True)
    if not all(leg["docked"] for leg in legs):
        (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8");print("手动走一圈没有走完，没有可用的标定结果");return 1
    # 3. Adjust.
    edges=calibration.measurements(c.events);datum=drawing.start_anchor;found=calibration.adjust(datum,drawing.anchor(datum).pose,edges)
    scene=calibration.calibrated(drawing,found["poses"],grid,c.config);scene.save(out/"scene.json");grid.save(out/"space.npz")
    looked=(grid.passes>=grid.needed)&~grid.struck
    report["space"]={"settings":space.settings(c.config),"range_sensor":c.config.raw.get("range_sensor"),"cells_the_body_passed_through":int(grid.swept.sum()),"cells_looked_through":int(looked.sum()),"cells_known_empty":int(grid.empty().sum()),
                     "cells_where_a_reading_met_something_undrawn":int(grid.struck.sum()),"obstacles_found":sum(bool(item.get("found")) for item in scene.obstacles),"unseen_boxes":len(scene.unseen),"clearance_factor":scene.clearance_factor}
    show=lambda rows:{"position_mm":round(1000*max(row["position_m"] for row in rows),4),"angle_deg":round(float(np.rad2deg(max(row["angle_rad"] for row in rows))),4)} if rows else None
    report["measurements"]=len(edges);report["loop_closing"]=[{"anchor":row["anchor"],"from":row["from"],"position_mm":round(row["position_m"]*1000,4),"angle_deg":round(float(np.rad2deg(row["angle_rad"])),4)} for row in found["closing"]]
    report["largest_residual"]=show(found["residuals"])
    report["against_the_world"]={"one_after_another":calibration.compare(found["chained"],world),"adjusted":calibration.compare(found["poses"],world)}
    worst=lambda rows:{"position_mm":max(row["position_mm"] for row in rows.values()),"angle_deg":max(row["angle_deg"] for row in rows.values())}
    report["largest_error"]={"drawing":worst(report["bench"]["off_drawing"]),"one_after_another":worst(report["against_the_world"]["one_after_another"]),"adjusted":worst(report["against_the_world"]["adjusted"])}
    report["scene"]=str((out/"scene.json").relative_to(ROOT))
    # 4. The planner on the calibrated scene, in the world as it stands.
    report["planner_on_calibrated"]=calibration.drive(scene,world,route);shown=["measurements","loop_closing","largest_residual","largest_error","space","planner_on_calibrated"]
    if not args.no_beam:
        beam=next(item for item in world.obstacles if item["name"]=="beam");centre,half=np.asarray(beam["position"]),np.asarray(beam["size"])
        inside=centre+half*np.array([[x,y,z] for x in np.linspace(-1,1,5) for y in np.linspace(-1,1,41) for z in np.linspace(-1,1,5)])
        report["beam"]={**beam,"met_by_the_range_sensor":bool(any(item.get("found") for item in scene.obstacles)),"any_of_it_in_space_taken_for_empty":bool(grid.open_at(inside).any())}
        # The same scene with the unseen space opened again: what closing it keeps the robot out of.
        report["planner_with_unseen_space_open"]=calibration.drive(calibration.vouched(scene),world,route);shown+=["beam","planner_with_unseen_space_open"]
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({key:report[key] for key in shown+["scene"]},ensure_ascii=False,indent=2))
    return 0 if report["planner_on_calibrated"]["walked_the_route"] else 1


if __name__=="__main__":
    raise SystemExit(main())