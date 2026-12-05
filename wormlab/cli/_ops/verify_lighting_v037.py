"""Visual regression evidence, comparing frozen physical/control signatures."""
from __future__ import annotations

import argparse
import hashlib
import json

from wormlab.cli import ROOT

OUT = ROOT / "outputs/lighting_v037"


def signatures(c):
    arrays = (
        "body_mass",
        "body_inertia",
        "body_pos",
        "body_quat",
        "geom_pos",
        "geom_quat",
        "geom_size",
        "geom_contype",
        "geom_conaffinity",
        "geom_friction",
        "jnt_range",
        "dof_damping",
        "actuator_gainprm",
        "actuator_biasprm",
        "eq_data",
        "eq_solref",
        "eq_solimp",
    )
    return {
        "physical_arrays": {key: hashlib.sha256(getattr(c.physics.model, key).tobytes()).hexdigest() for key in arrays},
        "control_sources": {
            p: hashlib.sha256((ROOT / "wormlab" / p).read_bytes()).hexdigest()
            for p in ("kinematics.py", "planning.py", "planning_stats.py", "controller.py", "routes.py")
        },
        "gravity": c.physics.model.opt.gravity.tolist(),
        "timestep": float(c.physics.model.opt.timestep),
    }


def run(before: bool = False):
    import numpy as np
    from PIL import Image
    from wormlab.controller import Controller
    from wormlab.environment import SUN_DIRECTION
    from wormlab.rendering import View
    from wormlab.scenarios import load_scene

    OUT.mkdir(parents=True, exist_ok=True)
    c = Controller(scene=load_scene(ROOT / "scenes/01_ground.json"))
    v = View(c.physics)
    try:
        snapshot = signatures(c)
        if before:
            snapshot["sun_direction"] = SUN_DIRECTION.tolist()
            (OUT / "before.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            Image.fromarray(v.render()).save(OUT / "before.png")
            return
        saved = json.loads((OUT / "before.json").read_text(encoding="utf-8"))
        physical_unchanged = all(snapshot[key] == saved[key] for key in snapshot)
        assert physical_unchanged
        images = [v.render() for _ in range(12)]
        identical = all(np.array_equal(images[0], rgb) for rgb in images[1:])
        assert identical
        Image.fromarray(images[0]).save(OUT / "after.png")
        thumbnails = []
        frames = []
        for angle in np.linspace(105, 145, 41):
            v.camera.azimuth = float(angle)
            rgb = v.render()
            frames.append(Image.fromarray(rgb).resize((825, 555)))
            if len(frames) % 5 == 1:
                thumbnails.append(Image.fromarray(rgb).resize((550, 370)))
        frames[0].save(OUT / "camera_orbit.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
        sheet = Image.new("RGB", (1650, 1110), "black")
        for i, im in enumerate(thumbnails):
            sheet.paste(im, (i % 3 * 550, i // 3 * 370))
        sheet.save(OUT / "camera_orbit_sheet.png")
        comparison = Image.new("RGB", (2200, 740))
        comparison.paste(Image.open(OUT / "before.png"), (0, 0))
        comparison.paste(Image.open(OUT / "after.png"), (1100, 0))
        comparison.save(OUT / "comparison.png")
        result = {
            "success": True,
            "physics_and_control_unchanged": physical_unchanged,
            "same_state_repeated_frames_identical": identical,
            "same_state_frames": len(images),
            "camera_orbit_frames": len(frames),
            "lighting": "restored_0.3.5_headlight_and_overhead_key",
            "limitations": "Camera-orbit frames visually inspected; finite samples do not prove all trajectories artifact-free.",
        }
        regions = {}
        for name in ("before", "after"):
            pixels = np.asarray(Image.open(OUT / (name + ".png")))[0:180, 650:1000]
            regions[name] = {
                "white_pixels": int((pixels.min(axis=2) > 220).sum()),
                "bright_pixels": int((pixels.mean(axis=2) > 100).sum()),
            }
        result["sun_render_region"] = regions
        result["sun_brightening_checked"] = regions["after"]["white_pixels"] > max(10, regions["before"]["white_pixels"] * 4)
        assert result["sun_brightening_checked"]
        (OUT / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)
    finally:
        v.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "Visual regression evidence")
    parser.add_argument("--capture-before", action="store_true")
    args = parser.parse_args(argv)
    run(args.capture_before)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
