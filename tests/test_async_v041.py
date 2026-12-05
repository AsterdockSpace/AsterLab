from threading import Event
import time

import numpy as np
from PIL import Image
from PySide6.QtCore import QCoreApplication

from wormlab.config import ROOT
from wormlab.controller import Controller
from wormlab.planner_process import PlannerProcess
from wormlab.recording import WindowRecorder
from wormlab.scenarios import load_scene


def test_cancelled_planning_cannot_deliver_a_result_and_recheck_rejects_bad_path():
    app = QCoreApplication.instance() or QCoreApplication([])
    controller = Controller(scene=load_scene(ROOT / "scenes/01_ground.json"))
    controller.select_anchor("g1")
    planner = PlannerProcess(None)
    results = []
    planner.result.connect(lambda result, token: results.append((token, result)))

    def cancel_first(stats, token):
        if token == 1:
            planner.cancel()
            planner.submit(controller, 2)

    def wait_for_results(count):
        deadline = time.monotonic() + 8
        while len(results) < count and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        assert len(results) == count

    planner.progress.connect(cancel_first)
    try:
        planner.submit(controller, 1)
        wait_for_results(1)
        token, result = results[0]
        assert token == 2 and result.success
        result.trajectory.points[1, 0] = np.deg2rad(200)
        planner.submit(controller, 3, checked_plan=result)
        wait_for_results(2)
        assert results[1][0] == 3
        assert isinstance(results[1][1], RuntimeError) and "复检失败" in str(results[1][1])
    finally:
        planner.close()


def test_recording_backpressure_skips_whole_pairs_and_drains_pending_frames(tmp_path):
    controller = Controller()
    record = WindowRecorder(controller.config, "同步测试", output=tmp_path / "episode")
    release = Event()
    original = record.recorder.capture

    def delayed_capture(*sample):
        assert release.wait(5)
        original(*sample)

    record.recorder.capture = delayed_capture
    camera = {"active_end": controller.free_end, "frame_valid": True, "render_policy": "raw_unmasked"}
    try:
        for i in range(5):
            snapshot = controller.snapshot()
            snapshot["sim_time_s"] = i * .1
            pixels = np.full((8, 8, 3), i * 30, dtype=np.uint8)
            record.capture(snapshot, pixels, None, pixels, camera)
    finally:
        release.set()
        path, validation, skipped = record.finish([]).result(timeout=10)
    assert skipped == 1 and validation["success"]
    assert validation["images"] == validation["raw_first_person_images"] == 4
    for i in range(4):
        for folder in ("frames", "first_person"):
            with Image.open(path / folder / f"{i:06d}.png") as image:
                assert np.all(np.asarray(image) == i * 30)
