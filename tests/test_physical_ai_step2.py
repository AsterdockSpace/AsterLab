"""Step 2 verification: 0.5 m Anchor payload model, L4 structured-light 6D refinement, Stage-2 socket policy, and L5 VLM + WorldModel rollout."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import numpy as np
import pytest

from wormlab import catalog
from wormlab.backend.bench import BenchBackend
from wormlab.config import ROOT, RobotConfig
from wormlab.controller import Controller
from wormlab.intent import Refused
from wormlab.objects import true_pose
from wormlab.rendering import View
from wormlab.scenarios import SceneSpec, load_scene
from wormlab.skills import Runner, make
from wormlab.tasks import decompose, plan_task, vlm_decompose


def attach_rgbd_camera(c, view):
    def seen(end):
        rgb, depth = view.render_first_person_rgbd(end)
        return rgb, view.first_person_calibration(end, status=view.eye_status[end]), depth

    c.camera = seen


def test_anchor_05m_payload_spec_and_compact_service_scene():
    cfg = RobotConfig(ROOT / "config" / "robots" / "anchor_05m.json")
    total_mass = sum(cfg["link_mass_kg"]) + 2. * cfg["gripper_mass_kg"]
    assert abs(total_mass - 4.7) < 1e-6
    assert cfg["torque_limit_nm"] == 150 and cfg["payload_spec"]["onboard_compute_tops"] == 266
    scene = catalog.stand(load_scene(ROOT / "scenes" / "examples" / "anchor_payload_service.json"), cfg)
    c = Controller(cfg, scene)
    assert c.environment["floating_base"] and c.environment["microgravity"] and c.environment["host_mass_kg"] == 420.
    assert not c.physics.penetration()
    # Walk one step on the floating 300 mm panel using the 0.5 m Anchor payload.
    runner = Runner(c, make("dock", {"anchor": "f0_1"}))
    runner.start()
    assert runner.run() and c.anchor_ids[c.support] == "f0_1"


def test_structured_light_6d_refinement_recovers_large_socket_thermal_offset():
    scene = load_scene(ROOT / "scenes" / "examples" / "plug_socket.json")
    data = scene.to_dict()
    # Inject a 5.3 mm thermal shift (> 4.0 mm passive compliance limit).
    data["sockets"][0]["misplaced_m"] = [.0046, -.0026]
    scene = SceneSpec.from_dict(data)
    c = Controller(scene=scene)
    # Stand beside the socket at g2 and mount the plug on free end B.
    c.reset()
    runner_walk = Runner(c, make("walk", {"to": "g2"}))
    runner_walk.start()
    assert runner_walk.run() and c.anchor_ids[c.support] == "g2"
    free = c.free_end
    c.mount_tool(free, "plug")

    actual_before = true_pose(c.outlet("s1")).copy()
    view = View(c.physics, 320, 240)
    try:
        attach_rgbd_camera(c, view)
        refine_skill = make("refine_target", {"socket": "s1", "distance_m": .16})
        runner_ref = Runner(c, refine_skill)
        runner_ref.start()
        assert runner_ref.run(), runner_ref.failure
        # Physical socket in world did not move, while controller's estimated pose converged within 1.2 mm of true socket!
        np.testing.assert_allclose(true_pose(c.outlet("s1")), actual_before, atol=1e-6)
        residual_mm = float(np.linalg.norm(c.outlet("s1")["misplaced_m"])) * 1000.
        assert residual_mm < 1.2, f"residual offset too large: {residual_mm:.2f} mm"

        # Now Stage-2 FollowPolicy inserts the plug into socket s1 and latches cleanly!
        pol_skill = make("follow_policy", {"policy": "local:servo", "socket": "s1", "privileged": True, "budget_s": 120.})
        runner_ins = Runner(c, pol_skill)
        runner_ins.start()
        assert runner_ins.run(), runner_ins.failure
        assert c.insertion_status("s1")["latched"]
    finally:
        view.close()


def test_structured_light_anchor_refinement_on_bench_backend():
    nominal = load_scene(ROOT / "scenes" / "01_ground.json")
    world_dict = nominal.to_dict()
    # True anchor g1 on the bench is thermally shifted by (+4.2, -2.5) mm.
    world_dict["anchors"][1]["pose"][0][3] += .0042
    world_dict["anchors"][1]["pose"][1][3] -= .0025
    world = SceneSpec.from_dict(world_dict)
    cfg = RobotConfig()
    bench = BenchBackend(cfg, world)
    c = Controller(cfg, nominal, backend=bench)
    view = View(bench.physics, 320, 240)
    try:
        attach_rgbd_camera(c, view)
        measured = c.perceive_target("anchor", "g1", apply=True)
        err_m = float(np.linalg.norm(c.scene.anchor("g1").pose[:3, 3] - world.anchor("g1").pose[:3, 3]))
        assert measured["applied"] and err_m < .0018, f"anchor refinement error {err_m*1000:.2f} mm"
    finally:
        view.close()


def test_l5_vlm_decomposition_and_world_model_precheck_and_momentum_stabilization():
    # Rule fallback parses refine_target naturally.
    scene = load_scene(ROOT / "scenes" / "examples" / "plug_socket.json")
    parsed = decompose("走到 地面 3，校准 插座 1，插入 插座 1", scene)
    assert [s["skill"] for s in parsed] == ["walk", "refine_target", "insert"]
    assert parsed[1]["params"] == {"socket": "s1"}

    # Mock VLM server: valid skill JSON succeeds; hallucinated skill or anchor is deterministically rejected.
    replies = []

    class VLMHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            content = replies.pop(0)
            body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), VLMHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    try:
        replies.append('```json\n{"steps": [{"skill": "walk", "params": {"to": "g2"}}, {"skill": "observe", "params": {"target": "g3"}}]}\n```')
        steps = vlm_decompose("去地面3附近观察地面4", scene, endpoint=url)
        assert [s["skill"] for s in steps] == ["walk", "observe"]

        replies.append('{"steps": [{"skill": "teleport", "params": {"to": "mars"}}]}')
        with pytest.raises(Refused, match="未知的技能"):
            vlm_decompose("瞬移到火星", scene, endpoint=url)
    finally:
        server.shutdown()

    # WorldModel catches missing tool before any motion starts.
    c = Controller(scene=scene)
    with pytest.raises(Refused, match="插拔工具"):
        plan_task(c, [{"skill": "insert", "params": {"socket": "s1"}}])

    # On a light free-floating host, WorldModel predicts drift and auto-injects restore_host when exceeding budget.
    orb = Controller(scene=load_scene(ROOT / "scenes" / "benches" / "ground_rectangle.json"), environment={"microgravity": True, "floating_base": True, "host_mass_kg": 80.})
    walk_steps = [{"skill": "dock", "params": {"anchor": "r1"}}, {"skill": "dock", "params": {"anchor": "r2"}}, {"skill": "dock", "params": {"anchor": "r3"}}]
    task, report = plan_task(orb, walk_steps, max_drift_deg=.15, auto_stabilize=True)
    assert report["feasible"] and any(s["skill"] == "restore_host" for s in task.steps)
    assert report["final_drift_deg"] < report["stabilized_from_drift_deg"]

    # Compare torque margin on 150 N·m anchor_05m vs 60 N·m default config.
    cfg_05 = RobotConfig(ROOT / "config" / "robots" / "anchor_05m.json")
    sc_05 = catalog.stand(load_scene(ROOT / "scenes" / "examples" / "anchor_payload_service.json"), cfg_05)
    c_05 = Controller(cfg_05, sc_05)
    c_05.mount_tool("B", "plug")
    _, rep_05 = c_05.preview_task([{"skill": "insert", "params": {"socket": "s1"}}])
    assert rep_05["feasible"] and rep_05["torque_limit_nm"] == 150. and 0 < rep_05["torque_margin_ratio"] < .15
