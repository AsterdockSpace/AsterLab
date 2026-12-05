<p align="right">English | <a href="README-cn.md">简体中文</a></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/asterdock-light.png">
    <img src="docs/images/readme/asterdock-dark.png" alt="ASTERDOCK" width="340">
  </picture>
</p>

<h1 align="center">AsterLab</h1>

<p align="center"><b>Every move in orbit is walked through on the ground first.</b></p>

<p align="center">
  ASTERDOCK SPACE open-source program · simulation, layered control and data engine for space robots<br>
  Its training, evaluation and mission-operations platform is <a href="https://github.com/AsterdockSpace/AsterStudio">AsterStudio</a>
</p>

![The inchworm arm in orbit](docs/images/readme/cover-arm.jpg)

AsterLab is the simulation console for a seven-degree-of-freedom inchworm robot: a locking mechanism at each end lets it walk across a spacecraft's surface by anchoring one end, then the other. MuJoCo computes the physics. On top sit a six-layer control stack for bounded autonomy and a toolchain that folds assets, data, training, evaluation and operations into command-line contracts. Whatever you can do in the window, you can do headless; whatever a person can do, an AI agent can too.

![Control stack and toolchain](docs/images/readme/stack.svg)

---

## In orbit

![On the surface of TESS: running a task from a free-floating base](docs/images/readme/orbit-tess.jpg)

In microgravity the host spacecraft floats free, and every acceleration of the arm feeds a reaction torque into it. AsterLab computes the base's angular momentum and drift along with the arm, and plans for the posture that disturbs it least.

| | |
| :-: | :-: |
| ![Pre-aligned at 80 mm, then docking along the axis](docs/images/readme/docking.jpg) | ![Low-disturbance posture with base drift monitoring](docs/images/readme/free-floating.jpg) |
| Pre-align at 80 mm, then dock straight in along the axis | Low-disturbance postures, angular momentum and base drift monitored live |

## On the Moon

![Working on the Yutu lunar rover](docs/images/readme/lunar-rover.jpg)

One-sixth gravity, a fixed base, parallel sunlight. An environment is just configuration: the same arm and the same control in a new environment make a new class of task.

## Skills and tasks

![Helping a jammed solar array deploy](docs/images/readme/task-solar-wing.jpg)

Walking, close-up inspection, fetching and stowing tools, grasping modules, force-controlled plugging and unplugging, helping a jammed solar array deploy. Skills chain into tasks, and every step states its preconditions, success criteria and failure handling; one sentence or one task file is enough to run it.

---

## Get started

Requires Python 3.12 or newer. On Windows, double-click `SETUP.bat`, then `START.bat`. On macOS and Linux:

```bash
./setup.sh
./start.sh
```

The interface starts in Chinese. Switch to English with the button at the right end of the title bar, or start with `./start.sh --lang en` (or `WORMLAB_LANG=en`); the same flag works for `python -m wormlab.cli`.

Run a task without a window:

```bash
./.venv/bin/python tools/run_task.py tasks/取回展示牌.json --scene scenes/03_transition.json
```

Run the whole-spacecraft benchmark, 13 cases on four placeholder satellites:

```bash
./.venv/bin/python tools/run_benchmark.py
```

Generate demonstrations in batches and write them as a versioned dataset:

```bash
./.venv/bin/python tools/generate_demos.py --count 20
```

Every command is listed by `./.venv/bin/python -m wormlab.cli --help`, across five domains: `asset`, `data`, `train`, `eval` and `ops`. Usage is in the [operator manual](docs/操作手册.md), design in the [technical design](docs/技术方案.md) and [interface spec](docs/2.0接口规范.md), training and evaluation in the [training and evaluation guide](docs/模型训练与评测指南.md); all four are in Chinese.

## What's in the repository

| Included | Not included |
| --- | --- |
| First-generation robot (`config/robot.json`): seven axes, locks at both ends | Second-generation robot and on-board payload configurations (opened generation by generation) |
| Six built-in scenes, six example scenes, two test benches | Spacecraft imported from CAD models (TESS, Landsat 8, Yutu and others; import them yourself with `asset`) |
| Four placeholder satellites; orbit, lunar and ground environments | Trained model weights and datasets |
| Control stack, skill library, toolchain and tests | |
| `wormcontrol/`, the host app that drives the real robot from a gamepad | |

The images above come from an internal build, and the screenshots show its Chinese interface. The white arm with ASTERDOCK lettering is the second-generation robot; TESS and Yutu are scenes imported from public models. The Python package and the interface still go by `wormlab` / WormLab.

## License

Code is open source under [Apache-2.0](LICENSE). Brand marks are not covered; sources for the Earth, star-field and other imagery are in the `SOURCES.md` of each directory under `assets/`.

© 2026 Asterdock Space (星坞空间（北京）科技有限公司) · <contact@asterdock.com>
