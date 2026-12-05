"""A rehearsal of a mission stood up as a local service: the robot on board, the link and the ground on one clock, with a console as its face.

``python -m wormlab.cli ops rehearse`` starts it. What a rehearsal is, and what crosses its link, is in ``wormlab.mission``; this is
only the door to it.
"""
from __future__ import annotations

from pathlib import Path
import sys
import time
from urllib.parse import unquote

from wormlab.cli._service import Handler as Answering, Service
from wormlab.i18n import tr


def serve(rehearsal, host="127.0.0.1", port=0):
    """Stand a rehearsal up as a local service, its clock running with the wall's. Returns the server; its address is ``server.address`` and ``server.shutdown()`` ends it.

    ``GET /state`` is what the ground has now, ``GET /preview?plan=<id>`` the ground's trial of a plan, kept from when it was made. ``POST /link`` takes ``{"preset"}``. ``POST /clock`` takes ``{"rate"}`` (0 stops the clock,
    1 keeps the wall's time, more runs ahead of it), ``{"advance_s"}`` or ``{"to_contact": true}``. ``POST /uplink`` takes a plan,
    ``POST /approve`` ``{"gate"}``, ``POST /stop`` ``{"reason"}`` and ``POST /resume`` nothing; each says what was sent and when it
    should arrive, or why nothing was: no contact, or the robot not in the state the plan is for. All answers are JSON.
    """
    from wormlab import drills
    from wormlab.intent import Refused
    from wormlab.mission import Differs

    service, clock = Service("wormlab-rehearsal"), {"rate": 1.}
    do = service.do

    def tick(passed):
        # Stepping the simulation cannot always keep up with a clock run fast: it does what it can and answers in between.
        rehearsal.advance(passed * clock["rate"] if rehearsal.space.resting else min(passed * clock["rate"], .5))

    class Handler(Answering):
        def _state(self):
            return {**rehearsal.state(), "rate": clock["rate"], "drill": drills.judge(rehearsal)}

        def do_GET(self):
            if self.path == "/state":
                self._reply(do(self._state))
            elif self.path == "/snapshot":
                self._reply({"snapshot": do(rehearsal.ground.snapshot_seen)})
            elif self.path.startswith("/preview?plan="):
                tried = rehearsal.ground.tried.get(unquote(self.path.split("=", 1)[1]))
                self._reply({"preview": tried} if tried else {"error": "没有这份剧本的预演"}, 200 if tried else 404)
            elif self.path == "/drills":
                self._reply({"drills": drills.listed()})
            else:
                self._reply({"error": "unknown"}, 404)

        def do_POST(self):
            try:
                sent = self._sent()
                if self.path == "/preview":
                    # A preview is a simulation of its own and touches nothing of the rehearsal but what the ground has been told: the clock runs on meanwhile.
                    return self._reply({"preview": rehearsal.preview(sent)})
                self._reply(*do(lambda: self._post(sent)))
            except Differs as differs:
                self._reply({"error": str(differs), "kind": "differs", "differs": differs.differs}, 409)
            except (Refused, KeyError, TypeError, ValueError) as wrong:
                self._reply({"error": str(wrong), "kind": "refused"}, 400)

        def _post(self, sent):
            """Carry out what was asked and say what to answer with."""
            more = {}
            if self.path == "/link":
                rehearsal.relink(sent["preset"])
            elif self.path == "/clock":
                if "rate" in sent:
                    if not 0 <= float(sent["rate"]) <= 1000:
                        raise Refused("时钟倍率须在 0 到 1000 之间")
                    clock["rate"] = float(sent["rate"])
                if "advance_s" in sent:
                    if not 0 <= float(sent["advance_s"]) <= 7 * 86400:
                        raise Refused("一次推进的时间须在 0 到 7 天之间")
                    rehearsal.advance(float(sent["advance_s"]))
                if sent.get("to_contact"):
                    rehearsal.to_contact()
            elif self.path in ("/uplink", "/approve", "/stop", "/resume"):
                if not rehearsal.link.in_contact(rehearsal.now):
                    wait = float(rehearsal.link.until_change(rehearsal.now))
                    return {"error": f"当前处于测控盲区，{wait:.0f} 秒后恢复通联", "kind": "blackout", "until_change_s": wait}, 409
                more["sent"] = (rehearsal.uplink(sent) if self.path == "/uplink" else rehearsal.approve(sent["gate"]) if self.path == "/approve"
                                else rehearsal.stop(sent.get("reason")) if self.path == "/stop" else rehearsal.resume())
            elif self.path == "/fault":
                more["fault"] = rehearsal.fault(**sent)
            elif self.path == "/drill":
                more["began"] = drills.begin(rehearsal, sent["id"])
            elif self.path == "/refine":
                return {"refinement": rehearsal.refinement(sent["anchor"], sent["centre_px"], sent["along_px"])}, 200
            else:
                return {"error": "unknown"}, 404
            return {**self._state(), **more}, 200

    return service.stand(Handler, tick, rehearsal.space.close, host, port)


def main(args) -> int:
    from wormlab import catalog
    from wormlab.anchor_layout import resolve_robot_config
    from wormlab.config import ROOT
    from wormlab.link import PRESETS
    from wormlab.mission import Rehearsal
    from wormlab.scenarios import load_scene
    from wormlab.tasks import Task, decompose, load_task

    if args.link not in PRESETS:
        print(tr("错误：没有链路预设 {link}（可选：{presets}）", link=args.link, presets='、'.join(PRESETS)), file=sys.stderr)
        return 2
    config = resolve_robot_config(args.robot)
    scene = catalog.stand_if_needed(load_scene(args.scene if Path(args.scene).is_absolute() else ROOT / args.scene, config=config), config)
    task = None
    if args.task:
        task = load_task(args.task) if Path(args.task).suffix == ".json" else Task(name=args.task, steps=decompose(args.task, scene))
    server = serve(Rehearsal(config, scene, args.link, task, args.seed), args.host, args.port)
    print(f"演练回路（{scene.id}，{args.robot}，{args.link}）在 {server.address} 提供服务，Ctrl+C 结束", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.shutdown()
    return 0
