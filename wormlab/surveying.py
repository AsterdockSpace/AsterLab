"""A bench calibrated from a desk: a person drives the robot round it by hand, through a browser, and the anchors are placed where the handovers found them.

What a calibration is, is in ``wormlab.calibration``: a drawing, a world whose
anchors stand a little off it, the handovers that measure where each anchor
really stands, the adjustment, and the cautious scene that comes of it. The
window has had this as a page of its own. Here it is the same round stood up
behind the desk an operator already drives from (``wormlab.teleop``): the same
devices, the same checks, the same picture of the robot, and beside them what
a calibration asks of a person. Open a bench. Bring the free end to each anchor
known only from the drawing, and register it where the lock holds the end. Come
back to where the round began. Have the anchors placed and the scene written.
Put that scene in the place of the drawing, and have the planner walk it.

Nothing is recorded as a demonstration here. The scene written is for a person
to look over, as it is from the window: it is put in the place of no scene but
the bench's own drawing, and only on this desk.

``wormlab.cli ops bench`` stands this up as a service.
"""
from __future__ import annotations

import shutil

import numpy as np

from . import calibration, space, twin
from .config import ROOT
from .intent import Refused, Survey
from .rendering import View
from .skills import Runner, make
from .teleop import Teleop

SCHEMA = "wormlab.bench_desk/1"
#: The size of the picture the free end's camera is drawn at for the desk.
PICTURE = (640, 430)


class BenchDesk(Teleop):
    """One operator's desk with a bench to calibrate on it in place of a task to demonstrate."""

    def __init__(self, base="ground_rectangle", seed=0, robot=None, beam=True, library=None, clock=None):
        super().__init__(base, "A", robot, seed, library or ROOT / "outputs" / "calibration" / ".desk", **({} if clock is None else {"clock": clock}))
        self.beam = bool(beam)
        self.target = None
        # The bench that is open: its drawing, the world as it stands, the scene calibrated from it once there is one, and whether that scene is the one stood on.
        self.bench, self.runner, self._seen, self.said = None, None, 0, ""

    # The bench

    def reset(self, seed=None, base=None, support=None, robot=None):
        """Open a bench: its anchors moved off the drawing by amounts drawn from the seed, the robot on its first anchor with only the drawing to go by."""
        told = {"base": base or self.told["base"], "support": "A", "robot": robot or self.told["robot"], "seed": int(self.told["seed"] if seed is None else seed)}
        if self.runner is not None and self.runner.active:
            raise Refused("规划器正在走路线，请待其完成或先停止")
        try:
            drawing, world, off = calibration.bench(told["base"], told["seed"], beam=self.beam)
        except (OSError, ValueError, KeyError) as failure:
            raise Refused(f"实验台 {told['base']} 没有打开：{failure}")
        self.told = told
        self.bench = {"drawing": drawing, "world": world, "off": off, "scene": None, "settled": None, "adopted": None, "rng": np.random.default_rng(told["seed"]), "found": {}}
        self._stand(drawing)
        # From here on what the hand-driven robot learns of the space round it is kept.
        self.c.watch_space(space.around(drawing, self.c.config))
        self.said = f"实验台 {told['seed']} 已打开：{sum(not anchor.surveyed for anchor in drawing.anchors)} 个锚点未标定。对接辅助已启用，手动目标会被引到已观测到的锚点位置。"
        return self.state()

    def _stand(self, scene):
        """Put the robot on the open bench, believing a scene, and write the model a viewer draws anew."""
        from .anchor_layout import resolve_robot_config

        config = None if self.told["robot"] == "default" else resolve_robot_config(self.told["robot"])
        c = calibration.stand(scene, self.bench["world"], config)
        c.set_assist(True)
        if self.view is not None:
            self.view.close()
        self.c, self.view, self.runner = c, View(c.physics, *PICTURE), None
        self.mouse.let_go(c)
        self._reading, self._lead, self._tapped, self._owed, self._picture, self._seen = None, None, set(), 0., (None, None), 0
        shutil.rmtree(self.kept / "model", ignore_errors=True)
        twin.write_model(c.physics, self.kept / "model", self.told["robot"])
        self.revision += 1

    @property
    def docked(self):
        """There is no one anchor to end on: the device leads for as long as the round goes on."""
        return False

    @property
    def instruction(self):
        return "把活动端带到未标定的锚点并登记，回到起始锚点闭环后解算"

    def record(self, *_, **__):
        raise Refused("标定时不录制示范片段")

    def dock(self, anchor=None):
        """Hand the support over to an anchor already surveyed: the one named, else the nearest the free end stands at. This is how the round closes on the anchor it began from."""
        from .intent import Transfer

        c = self.c
        if anchor is None:
            known = [station for station in c.scene.anchors if station.surveyed and station.id != c.anchor_ids[c.support]]
            if not known:
                raise Refused("没有可对接的已标定锚点")
            anchor = min(known, key=lambda station: np.linalg.norm(station.mate(c.free_end)[:3, 3] - c.backend.tcp(c.free_end)[:3, 3])).id
        c.submit(Transfer("teleop", anchor)).require()
        return self.state()

    def survey(self, anchor=None):
        """Register the anchor the free end has been seated in: the one named if it is not surveyed, else the nearest that is not."""
        self._idle()
        if anchor is not None and self.c.scene.anchor(anchor).surveyed:
            anchor = None
        self.c.submit(Survey("teleop", anchor)).require()
        return self.state()

    def settle(self):
        """Place the anchors where the handovers so far agree best, and write the scene that comes of it."""
        self._idle()
        c, bench = self.c, self.bench
        if bench["adopted"] is not None:
            raise Refused("已载入标定场景；要重新标定请重新打开实验台")
        if c.phase not in ("IDLE", "HELD"):
            raise Refused("当前动作执行中，请待其完成")
        drawing, edges = bench["drawing"], calibration.measurements(c.events)
        if not edges:
            raise Refused("尚无支撑交接的测量数据")
        grid = c.space
        found = calibration.adjust(drawing.start_anchor, drawing.anchor(drawing.start_anchor).pose, edges)
        scene = calibration.calibrated(drawing, found["poses"], grid, c.config)
        out = ROOT / "outputs" / "calibration" / bench["world"].id
        out.mkdir(parents=True, exist_ok=True)
        scene.save(out / "scene.json")
        if grid is not None:
            grid.save(out / "space.npz")
        against = calibration.compare(found["poses"], bench["world"])
        bench["scene"] = scene
        bench["settled"] = {
            "measurements": len(edges), "placed": len(found["poses"]) - 1, "left": sum(not anchor.surveyed for anchor in scene.anchors),
            "closing_mm": None if not found["closing"] else round(1000 * max(row["position_m"] for row in found["closing"]), 3),
            "residual_mm": round(1000 * max(row["position_m"] for row in found["residuals"]), 3),
            # How far each anchor was placed from where it really stands: only a simulation knows this.
            "against_the_world": against, "worst_mm": max(row["position_mm"] for row in against.values()),
            "unseen_boxes": len(scene.unseen), "obstacles_found": sum(bool(item.get("found")) for item in scene.obstacles), "clearance_factor": scene.clearance_factor,
            "scene": str((out / "scene.json").relative_to(ROOT)),
        }
        self.said = "已解算锚点位置并生成标定场景。"
        return self.state()

    def adopt(self, vouch=False):
        """Put the calibrated scene in the place of the drawing, the robot back on its first anchor. ``vouch`` is a person's word that nothing stands in the space nobody looked at: it opens that space again, and only a person can give it."""
        self._idle()
        scene = self.bench["scene"]
        if scene is None:
            raise Refused("请先解算锚点位置并生成场景")
        opened = bool(vouch) and bool(scene.unseen)
        self._stand(calibration.vouched(scene) if opened else scene)
        self.bench["adopted"] = {"vouched": opened}
        left = sum(not anchor.surveyed for anchor in self.c.scene.anchors)
        self.said = "已载入标定场景，机器人回到起始锚点。" + (f"还有 {left} 个锚点未标定，路线经过它们时会被拒绝。" if left else "可以让规划器走一遍路线。") + (
            "未观测空间已经人工确认，限制已解除。" if opened else "规划器只在手动操作时经过或观测过的空间内运动。" if scene.unseen else "")
        return self.state()

    def walk(self, route=None):
        """Have the planner walk a route on the scene stood on, in the world as it stands: the scene's own route unless another is given."""
        self._idle()
        c = self.c
        if self.bench["adopted"] is None:
            raise Refused("请先载入标定场景")
        route = list(route or c.scene.route)
        runner = Runner(c, make("walk", {"route": route}))
        runner.start()
        self.runner, self._first = runner, len(c.events)
        self.bench.update(walked=None, walking={"route": route, "deepest_m": 0.})
        self.said = "规划器正在走路线。"
        return self.state()

    def stop(self, reason=None):
        if self.runner is not None and self.runner.active:
            self.runner.stop()
        return super().stop(reason)

    def _idle(self):
        if self.bench is None:
            raise Refused("请先打开实验台")
        if self.runner is not None and self.runner.active:
            raise Refused("规划器正在走路线，请待其完成或先停止")

    # Time

    def advance(self, seconds):
        """Let time go by as at any desk, the planner walking its route when it has one; and keep the controller told where the anchors it has only a drawing of are seen to stand."""
        if self.runner is not None and self.runner.active:
            c, steps = self.c, max(1, round(.02 / self.c.config["timestep_s"]))
            going = self.bench["walking"]
            self._owed += float(seconds)
            while self._owed >= .02 and self.runner.active:
                self._owed -= .02
                once = iter((False, True))
                self.runner.run(steps, until=lambda: next(once))
                going["deepest_m"] = max(going["deepest_m"], float(c.physics.penetration()))
            if not self.runner.active:
                walked = self.runner.failure is None and c.anchor_ids[c.support] == going["route"][-1]
                self.bench["walked"] = {"ok": bool(walked), "failure": self.runner.failure, "handovers": sum(event["kind"] == "support_transferred" for event in c.events[self._first:]), "of": len(going["route"]),
                                        "deepest_contact_mm": round(1000 * going["deepest_m"], 3)}
                self.said = "规划器已在标定场景上走完路线。" if walked else f"规划器没有走完路线：{self.runner.failure}"
        else:
            super().advance(seconds)
        self._tick()

    def _tick(self):
        c, bench = self.c, self.bench
        if bench is None:
            return
        if len(c.events) < self._seen:
            self._seen = 0
        fresh, self._seen = c.events[self._seen:], len(c.events)
        # After every handover the robot is reckoned from another anchor: what was seen before is looked for again.
        calibration.look(c, bench["world"], bench["rng"], again=any(event["kind"] in ("support_transferred", "reset") for event in fresh))
        for event in fresh:
            if event["kind"] == "anchor_surveyed":
                bench["found"][event["anchor_id"]] = {"off_drawing_mm": round(1000 * float(event["off_drawing_m"]), 2), "off_drawing_deg": round(float(np.rad2deg(event["off_drawing_rad"])), 2)}
                left = sum(not anchor.surveyed for anchor in c.scene.anchors)
                self.said = f"已登记 {c.scene.anchor(event['anchor_id']).name}：离图纸 {event['off_drawing_m'] * 1000:.1f} mm / {np.rad2deg(event['off_drawing_rad']):.1f}°。" + (
                    f"还有 {left} 个锚点未标定。" if left else "全部锚点已登记；回到起始锚点对接一次完成闭环，然后解算。")
            elif event["kind"] == "anchor_off_scene":
                self.said = f"{c.scene.anchor(event['anchor_id']).name} 实测位置与场景相差 {event['position_m'] * 1000:.1f} mm / {np.rad2deg(event['angle_rad']):.1f}°，建议重新标定。"

    # What is shown

    def state(self):
        told = super().state()
        c, bench = self.c, self.bench
        edges = calibration.measurements(c.events) if bench["adopted"] is None else []
        told["bench"] = {
            "schema": SCHEMA, "seed": self.told["seed"], "base": self.told["base"], "beam": self.beam, "said": self.said,
            # The anchors as the controller has them: surveyed or known only from the drawing, and where the round began.
            "anchors": [{"id": station.id, "name": station.name, "surveyed": bool(station.surveyed), "datum": station.id == bench["drawing"].start_anchor,
                         "seen": station.id in c.sightings, **bench["found"].get(station.id, {})} for station in c.scene.anchors],
            "measurements": len(edges), "closed": any(not edge["survey"] for edge in edges), "settled": bench["settled"], "adopted": bench["adopted"],
            "walking": bool(self.runner is not None and self.runner.active), "walked": bench.get("walked"), "route": list(c.scene.route),
            "ranges": calibration.RANGES,
        }
        return told
