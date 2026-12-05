"""Measure actual observer response and two physical docking legs."""
from __future__ import annotations

import argparse
import json

from wormlab.cli import ROOT


def run(speed: int = 2):
    import numpy as np
    from PIL import Image
    from wormlab.controller import Controller
    from wormlab.rendering import View
    from wormlab.scenarios import load_scene

    OUT = ROOT / 'outputs/camera_v038'
    if speed != 2:
        OUT = OUT / f'speed_{speed}'
    OUT.mkdir(parents=True, exist_ok=True)
    c = Controller(scene=load_scene(ROOT / 'scenes/01_ground.json'))
    v = View(c.physics, 1000, 650)
    rows = []
    dt = .04
    v.follow_enabled = True
    try:
        for i in range(1500):
            t = i * dt
            if i == 250: v.resize(440, 1000)
            if i == 625: v.resize(1000, 650)
            if i == 800: v.request_zoom(1000)
            if i == 1100: v.request_reset(c.scene.camera)
            previous = v.camera.distance; look = v.camera.lookat.copy(); v.update_camera(dt)
            rate = abs(np.log(v.camera.distance / previous)) / dt
            allowed = .20 if v.follow_enabled else .40
            assert rate <= allowed + 1e-8
            assert np.linalg.norm(v.camera.lookat - look) <= 1.2 * dt + 1e-8
            rows.append({'time_s': t, 'distance_m': v.camera.distance, 'log_rate_per_s': rate, 'limit_per_s': allowed})
        (OUT / 'response.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
        v.follow_enabled = True
        for _ in range(200): v.update_camera(dt)
        frames = []; moving = []; all_inside = True
        for aid in ('g1', 'g2'):
            c.select_anchor(aid); result = c.plan_target(); assert result.success, result.message; c.execute(result)
            count = 0
            while c.phase == 'MOVING':
                c.step(round(dt * speed / c.config['timestep_s'])); before = v.camera.distance; v.update_camera(dt); count += 1
                assert abs(np.log(v.camera.distance / before)) <= .20 * dt + 1e-9
                if count % 3 == 0:
                    rgb = v.render(); points = [v.project(p) for p in v.robot_bounds_points()]
                    inside = all(p is not None and 0 < p[0] < v.width and 0 < p[1] < v.height for p in points)
                    all_inside &= inside; frames.append(Image.fromarray(rgb).resize((800, 520)))
                    moving.append({'sim_time_s': float(c.physics.data.time), 'distance_m': v.camera.distance, 'all_inside': inside})
            assert c.phase == 'IDLE', c.message
            c.request_transfer(aid)
            while c.phase == 'TRANSFER': c.step(20); v.update_camera(.02)
        assert all_inside
        frames[0].save(OUT / 'stable_follow.gif', save_all=True, append_images=frames[1:], duration=120, loop=0)
        Image.fromarray(v.render()).save(OUT / 'stable_follow.png')
        result = {'success': True, 'response_samples': len(rows), 'follow_log_rate_limit_per_s': .20, 'manual_log_rate_limit_per_s': .40, 'max_observed_log_rate_per_s': max(r['log_rate_per_s'] for r in rows), 'physical_docking_legs': 2, 'moving_frames': len(moving), 'all_moving_frames_inside': all_inside, 'moving_distance_min_m': min(r['distance_m'] for r in moving), 'moving_distance_max_m': max(r['distance_m'] for r in moving), 'absolute_joint_limits_deg': np.rad2deg(c.config.limits).tolist(), 'first_person_policy': 'raw_unmasked', 'moving_samples': moving}
        result['time_scale'] = speed
        (OUT / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps({k: v for k, v in result.items() if k != 'moving_samples'}), flush=True)
    finally:
        v.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else 'Measure actual observer response')
    parser.add_argument('--speed', type=int, choices=[1, 2, 4], default=2)
    args = parser.parse_args(argv)
    run(args.speed)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())