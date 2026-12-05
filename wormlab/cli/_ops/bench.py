"""A bench to calibrate stood up as a local service: the desk an operator drives from, with a bench on it in place of a task.

``python -m wormlab.cli ops bench`` starts it. What the round is, is in ``wormlab.surveying``; the door is the desk's own (``wormlab.cli._data_teleop``).
"""
from __future__ import annotations

import sys
import time
from wormlab.i18n import tr


def main(args) -> int:
    from wormlab.cli._data_teleop import serve
    from wormlab.intent import Refused
    from wormlab.surveying import BenchDesk

    try:
        desk = BenchDesk(args.base, args.seed, args.robot, beam=not args.no_beam)
        server = serve(desk, args.host, args.port)
    except Refused as refused:
        print(tr("错误：{refused}", refused=tr(refused)), file=sys.stderr)
        return 2
    print(f"实验台标定服务（{desk.bench['world'].id}，{desk.told['robot']}）在 {server.address} 提供服务，Ctrl+C 结束", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.shutdown()
    return 0
