"""Try a policy on the first task in settings it has not seen, with the planner beside it on the same settings.

The settings come from seeds, as a demonstration's do: either the test part
of a dataset manifest, which a model trained on the rest has not seen, or a
range of seeds. Each attempt is measured the same way whoever drives:
success, how far the end was from the mating pose when the lock was asked
for, time, actions refused by the controller's checks, take-overs, and how
long the policy took to answer.

    ./.venv/bin/python tools/evaluate_policy.py --policy local:servo --privileged --seeds 100-111
    ./.venv/bin/python tools/evaluate_policy.py --policy http://127.0.0.1:8765 --dataset outputs/episodes/dock_demos/datasets/dock-0.1.json
    ./.venv/bin/python tools/evaluate_policy.py --seeds 100-111            # the planner alone
    ./.venv/bin/python tools/evaluate_policy.py --policy local:servo --privileged --seeds 100-103 --category support_b
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormlab.cli.eval import policy_main as main, _run_policy_subcommand as evaluate_policy

if __name__ == "__main__":
    raise SystemExit(main())
