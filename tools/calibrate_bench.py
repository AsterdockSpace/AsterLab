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
# 兼容转发入口：底层实现已统一迁入 wormlab.cli._ops.calibrate_bench
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli._ops import calibrate_bench as _impl

main = _impl.main
ROOT = _impl.ROOT

__all__ = ["main", "ROOT"]


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str] | None = None) -> int:
    return _impl.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
