"""An operator's desk stood up as a local service: a robot stood ready, driven through a device a browser reads, recorded as demonstrations.

``python -m wormlab.cli data teleop`` starts it. What the desk is and does is in ``wormlab.teleop``; this is only the door to it.
"""
from __future__ import annotations

import mimetypes
import sys
import time
from urllib.parse import unquote

from wormlab.cli._service import Handler as Answering, Service
from ..i18n import tr

#: The fastest the simulation is let run ahead of the wall when it has fallen behind, so that answers keep coming.
MOST_S = .1


#: What a desk with a bench on it is asked besides: register the anchor the end is seated in, place the anchors and write the scene, stand on that scene, have the planner walk it.
BENCH = {
    "/survey": lambda desk, sent: desk.survey(sent.get("anchor")),
    "/settle": lambda desk, sent: desk.settle(),
    "/adopt": lambda desk, sent: desk.adopt(sent.get("vouch", False)),
    "/walk": lambda desk, sent: desk.walk(sent.get("route")),
}


def serve(desk, host="127.0.0.1", port=0):
    """Stand a desk up as a local service, its simulation keeping the wall's time. Returns the server; its address is ``server.address`` and ``server.shutdown()`` ends it.

    ``GET /state`` is how the desk stands, ``GET /mapping`` what the device means, ``GET /camera.jpg`` what the free end's camera sees and
    ``GET /model/<file>`` the model a viewer draws. ``POST /device`` takes a reading ``{"kind", "axes", "buttons", "view"}`` and ``POST /lead``
    where the end is being dragged to, ``{"pose"}``; both answer only how many have been heard. ``POST /settings`` takes ``{"frame", "pace", "assist"}``, ``/stop`` ``{"reason"}``, ``/resume`` nothing,
    ``/dock`` ``{"anchor"}``, ``/reset`` ``{"seed", "base", "support", "robot"}`` and ``/record`` ``{"action": "start" | "finish" | "discard", ...}``;
    each answers with the state. A desk with a bench to calibrate on it takes besides ``/survey`` ``{"anchor"}``, ``/settle`` nothing, ``/adopt`` ``{"vouch"}``
    and ``/walk`` ``{"route"}``. What is refused answers 400 with ``{"error", "kind": "refused"}``.
    """
    from wormlab.intent import Refused

    service = Service("wormlab-teleop")
    do = service.do
    do(lambda: desk.c is None and desk.reset(seed=desk.told["seed"]))

    class Handler(Answering):
        def do_GET(self):
            try:
                if self.path == "/state":
                    self._reply(do(desk.state))
                elif self.path == "/mapping":
                    self._reply(desk.mapping())
                elif self.path.split("?")[0] == "/camera.jpg":
                    self._send(do(desk.camera), "image/jpeg")
                elif self.path.startswith("/model/"):
                    name = unquote(self.path[len("/model/"):].split("?")[0])
                    # Read where the model is written, so that a setting being made anew is never read half written.
                    self._send(do(lambda: desk.model(name).read_bytes()), mimetypes.guess_type(name)[0] or "application/octet-stream")
                else:
                    self._reply({"error": "unknown"}, 404)
            except KeyError:
                self._reply({"error": "unknown"}, 404)

        def do_POST(self):
            try:
                sent = self._sent()
                self._reply(*do(lambda: self._post(sent)))
            except (Refused, KeyError, TypeError, ValueError) as wrong:
                self._reply({"error": str(wrong), "kind": "refused"}, 400)

        def _post(self, sent):
            """Carry out what was asked and say what to answer with."""
            if self.path == "/device":
                return {"heard": desk.hear(sent["kind"], sent["axes"], sent.get("buttons", ()), sent.get("view"))}, 200
            if self.path == "/lead":
                return {"heard": desk.lead(sent["pose"])}, 200
            if self.path == "/settings":
                return desk.settle(sent.get("frame"), sent.get("pace"), sent.get("assist")), 200
            if self.path == "/stop":
                return desk.stop(sent.get("reason")), 200
            if self.path == "/resume":
                return desk.resume(), 200
            if self.path == "/dock":
                return desk.dock(sent.get("anchor")), 200
            if self.path == "/reset":
                return desk.reset(sent.get("seed"), sent.get("base"), sent.get("support"), sent.get("robot")), 200
            # A desk with a bench to calibrate on it (``wormlab.surveying``) answers these besides.
            if self.path in BENCH and hasattr(desk, "survey"):
                return BENCH[self.path](desk, sent), 200
            if self.path == "/record":
                return desk.record(sent["action"], sent.get("operator"), sent.get("outcome"), sent.get("note"), sent.get("tags")), 200
            return {"error": "unknown"}, 404

    return service.stand(Handler, lambda passed: desk.advance(min(passed, MOST_S)), desk.close, host, port)


def main(args) -> int:
    from wormlab.intent import Refused
    from wormlab.teleop import Teleop

    try:
        desk = Teleop(args.base, args.support, args.robot, args.seed, args.library, args.pod, args.operator)
        server = serve(desk, args.host, args.port)
    except Refused as refused:
        print(tr("错误：{refused}", refused=tr(refused)), file=sys.stderr)
        return 2
    print(f"遥操作服务（{desk.c.scene.id}，{desk.told['robot']}）在 {server.address} 提供服务，Ctrl+C 结束", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.shutdown()
    return 0
