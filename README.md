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

## Install and run locally

**Requirements**: Python 3.12 or newer (64-bit on Windows), on macOS, Linux or Windows. The first install needs the network; after that everything runs offline. No GPU is needed, since simulation and control run on the CPU; only model training uses a second environment (see below).

**1. Get the code**

```bash
git clone https://github.com/AsterdockSpace/AsterLab.git
cd AsterLab
```

**2. Install**: creates `.venv` in the repository and installs the pinned dependencies. Needed once.

| macOS / Linux | Windows |
| --- | --- |
| `./setup.sh` | double-click `SETUP.bat` |

If the system `python3` is older than 3.12, name the interpreter: `PYTHON=/path/to/python3.12 ./setup.sh`.

**3. Open the window**

| macOS / Linux | Windows |
| --- | --- |
| `./start.sh` | double-click `START.bat` |

The window opens on the scene "01 地面往复行走" (walking back and forth on the ground), with one end of the robot already locked to the ground. The interface starts in Chinese. Switch to English with the button at the right end of the title bar, or start with `./start.sh --lang en` (or `WORMLAB_LANG=en`).

**4. Self-check (optional)**: `./check.sh` (`CHECK.bat` on Windows) runs the offline acceptance and writes its report to `outputs/acceptance_report.html`.

New here? Follow the [operator manual](docs/操作手册.md) from chapter 1, "启动与界面总览" (starting up and the interface at a glance).

## Command line

Everything the window does has a command, and there is one entry point:

```bash
./.venv/bin/python -m wormlab.cli <domain> <command> [options]
```

On Windows, use `.venv\Scripts\python.exe` in place of `./.venv/bin/python`. Add `--help` at any level, and `--lang en` for English output:

```bash
./.venv/bin/python -m wormlab.cli --lang en --help       # the five domains
./.venv/bin/python -m wormlab.cli ops --help             # every command in a domain
./.venv/bin/python -m wormlab.cli ops run-task --help    # one command's options
```

| Domain | Covers | Common commands |
| --- | --- | --- |
| `asset` | Spacecraft and robot assets | `import-step` imports a STEP / GLB model, `audit` checks anchors and docking corridors, `inspect` renders inspection views |
| `data` | Demonstrations and datasets | `record` records demonstrations in batches, `index` lists the episode library, `split` builds dataset splits, `export` writes a LeRobot dataset |
| `train` | Training and policy serving | `presets` lists presets, `run` trains, `check-ckpt` verifies a checkpoint, `serve` starts a policy server |
| `eval` | Evaluation and benchmarks | `benchmark` for the whole-spacecraft benchmark, `policy` for closed-loop policy evaluation, `grasp` / `insert` / `wing` and other skill evaluations |
| `ops` | Running and upkeep | `run-task` runs a task without a window, `calibrate` calibrates a test bench, `checks` runs the tiered regression checks |

A few commands you can run as they are:

```bash
# Run a task without a window: give it a task file, or one sentence (in Chinese)
./.venv/bin/python -m wormlab.cli ops run-task tasks/取回展示牌.json --scene scenes/03_transition.json
./.venv/bin/python -m wormlab.cli ops run-task "走到地面 2" --scene scenes/01_ground.json

# Whole-spacecraft benchmark: list the 13 cases on four placeholder satellites, then run them all; the report goes to outputs/benchmark/
./.venv/bin/python -m wormlab.cli eval benchmark --list
./.venv/bin/python -m wormlab.cli eval benchmark

# Record 20 demonstrations into an episode library, then list it and verify every episode
./.venv/bin/python -m wormlab.cli data record --count 20 --out outputs/episodes/demo
./.venv/bin/python -m wormlab.cli data index outputs/episodes/demo --check

# Import your own spacecraft model (install the import dependencies once first)
./.venv/bin/python -m pip install -r requirements-tools.txt
./.venv/bin/python -m wormlab.cli asset import-step path/to/sat.step --id my_sat --name "My satellite"
```

The scripts of the same names under `tools/` (`tools/run_task.py`, `tools/run_benchmark.py`, `tools/generate_demos.py` and so on) forward to these commands; either form works. The full table of commands and options is in [tools/README.md](tools/README.md).

**The training environment** is kept apart from the simulation one, in `.venv-train`, and is needed only to export LeRobot datasets and train models. Its install steps are at the top of [requirements-train.txt](requirements-train.txt) and in chapter 3 of the [training and evaluation guide](docs/模型训练与评测指南.md).

**wormControl**, the host app that drives the real robot from a gamepad, is a separate program: `./start_wormcontrol.sh` (`START_WORMCONTROL.bat` on Windows). It has a built-in simulation mode, so you can try it with no hardware attached; see the [wormControl manual](docs/wormcontrol/使用手册.md).

## Where the documentation is

Everything is under [`docs/`](docs/), in Chinese only for now.

| Document | Read it when |
| --- | --- |
| [Operator manual](docs/操作手册.md) | **Start here.** Goes through the interface page by page: views, keyboard and mouse, manual control, tasks, policies, calibration, recording, data, evaluation. Chapter 17 covers common situations, chapter 18 where each kind of file lives |
| [tools/README.md](tools/README.md) | Every command-line command, with options and examples |
| [Training and evaluation guide](docs/模型训练与评测指南.md) | Training environment, datasets, training and closed-loop evaluation |
| [Technical design](docs/技术方案.md) | The six-layer control stack and overall design |
| [Interface spec 2.0](docs/2.0接口规范.md) | Data formats and interface definitions |
| [wormControl manual](docs/wormcontrol/使用手册.md) | The gamepad host app for the real robot; wiring, troubleshooting and gamepad notes sit beside it |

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
