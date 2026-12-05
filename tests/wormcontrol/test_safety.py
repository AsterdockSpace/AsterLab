"""安全设施：防坠守卫、就绪检查、锚点互锁、示教能力探测。

这些都是"拦得住/拦不住"的判断，错一次就是撞机或砸臂，所以判据要**逐条**测。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.core.clamp import ClampStatus  # noqa: E402
from wormcontrol.models import AnchorConfig, AxisConfig  # noqa: E402
from wormcontrol.safety import dropguard as dg  # noqa: E402
from wormcontrol.safety import readiness as rd  # noqa: E402
from wormcontrol.teach import probe as tp  # noqa: E402

_JOINT = AxisConfig("J1", "xinxieji", 1, limit_deg=(-90.0, 90.0))
_JOINT2 = AxisConfig("J2", "xinxieji", 2)
_ANCHOR = AxisConfig(
    "L0",
    "damiao",
    8,
    mst_id=24,
    p_max=12.5,
    v_max=30.0,
    t_max=10.0,
    role="anchor",
    anchor=AnchorConfig(mode="clamp", clamp_deg=15.0, release_deg=0.0, tol_deg=3.0),
)

_TORQUE_ANCHOR = AxisConfig(
    "L0",
    "damiao",
    8,
    mst_id=24,
    p_max=12.5,
    v_max=30.0,
    t_max=10.0,
    role="anchor",
    anchor=AnchorConfig(
        mode="clamp",
        clamp_style="torque",
        clamp_deg=15.0,
        release_deg=0.0,
        tol_deg=3.0,
    ),
)


class TestDropGuard(unittest.TestCase):
    def test_disarmed_never_triggers(self) -> None:
        guard = dg.DropGuard()
        guard.bind_axes({"J1"})
        self.assertEqual(guard.update({"J1": 0.0}, 1.0), [])
        self.assertEqual(guard.update({"J1": 100.0}, 1.01), [])

    def test_speed_over_limit_triggers(self) -> None:
        guard = dg.DropGuard()
        guard.arm()
        guard.bind_axes({"J1"})
        guard.update({"J1": 0.0}, 1.0)
        # 0.02 s 走 3° = 150 °/s，单拍跳变只有 3°（不触发跳变规则，只触发速度规则）
        events = guard.update({"J1": 3.0}, 1.02)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].axis, "J1")
        self.assertIn("下坠", events[0].reason)

    def test_normal_hand_motion_is_quiet(self) -> None:
        guard = dg.DropGuard()
        guard.arm()
        guard.bind_axes({"J1"})
        guard.update({"J1": 0.0}, 1.0)
        self.assertEqual(guard.update({"J1": 1.5}, 1.1), [])  # 15 °/s 手掰

    def test_jump_without_speed_still_triggers(self) -> None:
        """时间差很大时速度可能很小，但"单拍跳变"仍然要抓（编码器异常）。"""
        guard = dg.DropGuard()
        guard.arm()
        guard.bind_axes({"J1"})
        guard.update({"J1": 0.0}, 1.0)
        events = guard.update({"J1": 9.0}, 5.0)  # 2.25 °/s 但跳了 9°
        self.assertEqual(len(events), 1)
        self.assertIn("跳变", events[0].reason)

    def test_unbound_axes_are_ignored(self) -> None:
        guard = dg.DropGuard()
        guard.arm()
        guard.bind_axes({"J1"})
        guard.update({"J1": 0.0, "J2": 0.0}, 1.0)
        events = guard.update({"J1": 0.1, "J2": 50.0}, 1.1)
        self.assertEqual(events, [])

    def test_too_short_dt_is_skipped(self) -> None:
        guard = dg.DropGuard()
        guard.arm()
        guard.bind_axes({"J1"})
        guard.update({"J1": 0.0}, 1.0)
        self.assertEqual(guard.update({"J1": 50.0}, 1.001), [])

    def test_blind_axes_reported(self) -> None:
        guard = dg.DropGuard()
        guard.arm()
        guard.bind_axes({"J1", "J2"})
        guard.update({"J1": 0.0}, 1.0)  # 只有 J1 有反馈
        self.assertEqual(guard.blind_axes, ("J2",))
        guard.update({"J1": 0.1, "J2": 0.0}, 1.1)
        self.assertEqual(guard.blind_axes, ())

    def test_disarm_keeps_history_for_diagnostics(self) -> None:
        """``disarm`` 只停监视，**不**清历史：砸过一次的记录要留给事后排查。"""
        guard = dg.DropGuard()
        guard.arm()
        guard.bind_axes({"J1"})
        guard.update({"J1": 0.0}, 1.0)
        guard.update({"J1": 30.0}, 1.1)
        self.assertEqual(len(guard.history), 1)
        guard.disarm()
        self.assertEqual(len(guard.history), 1)
        self.assertFalse(guard.armed)
        # 重新 arm 才清
        guard.arm()
        self.assertEqual(guard.history, ())


class TestReadiness(unittest.TestCase):
    def _base(self, **overrides):
        params = dict(
            connected=True,
            estop=False,
            axes=[_JOINT, _JOINT2],
            online={"J1": True, "J2": True},
            errors={"J1": (), "J2": ()},
            pose={"J1": 10.0, "J2": 5.0},
            limits={"J1": (-90.0, 90.0)},
        )
        params.update(overrides)
        return rd.check_readiness(**params)

    def test_all_good(self) -> None:
        report = self._base()
        self.assertTrue(report.ready, report.summary())
        self.assertIn("全过", report.summary())

    def test_not_connected_blocks(self) -> None:
        report = self._base(connected=False)
        self.assertFalse(report.ready)
        self.assertIn("总线已连接", report.summary())

    def test_estop_blocks(self) -> None:
        report = self._base(estop=True)
        self.assertFalse(report.ready)
        self.assertIn("急停", report.summary())

    def test_busy_stress_release_blocks(self) -> None:
        report = self._base(busy=True)
        self.assertFalse(report.ready)
        self.assertIn("放松", report.as_text())
        # 默认 busy=False，不能影响旧调用
        self.assertTrue(self._base().ready)

    def test_offline_axis_blocks(self) -> None:
        report = self._base(online={"J1": True, "J2": False})
        self.assertFalse(report.ready)
        self.assertIn("J2", report.as_text())

    def test_motor_error_blocks(self) -> None:
        report = self._base(errors={"J1": ("过温",), "J2": ()})
        self.assertFalse(report.ready)
        self.assertIn("过温", report.as_text())

    def test_limit_violation_in_targets(self) -> None:
        report = self._base(targets=[{"J1": 120.0}])
        self.assertFalse(report.ready)
        self.assertIn("#1", report.as_text())

    def test_targets_within_limits_ok(self) -> None:
        report = self._base(targets=[{"J1": 45.0}])
        self.assertTrue(report.ready, report.as_text())

    def test_anchor_not_learned_is_a_warning_not_a_block(self) -> None:
        """没学习过锚点位置只提醒、不拦：电机仍然锁着，第一次用的人不该被卡在门口。"""
        anchor = AxisConfig(
            "L0", "damiao", 8, mst_id=24, p_max=12.5, v_max=30.0, t_max=10.0, role="anchor"
        )  # anchor 默认未学习
        report = rd.check_readiness(
            connected=True,
            estop=False,
            axes=[anchor],
            online={"L0": True},
            errors={"L0": ()},
            pose={"L0": 0.0},
        )
        self.assertTrue(report.ready, report.as_text())
        self.assertIn("学习", report.as_text())

    def test_anchor_released_blocks(self) -> None:
        """锚点松着力 = 没上锚，必须拦。"""
        report = rd.check_readiness(
            connected=True,
            estop=False,
            axes=[_ANCHOR],
            online={"L0": True},
            errors={"L0": ()},
            pose={"L0": 15.0},
            modes={"L0": "released"},
        )
        self.assertFalse(report.ready)
        self.assertIn("松开", report.as_text())

    def test_anchor_must_be_at_clamp(self) -> None:
        report = rd.check_readiness(
            connected=True,
            estop=False,
            axes=[_ANCHOR],
            online={"L0": True},
            errors={"L0": ()},
            pose={"L0": 5.0},  # 夹紧位是 15°
        )
        self.assertFalse(report.ready)
        text = report.as_text()
        self.assertIn("夹紧", text)
        self.assertIn("差", text)

    def test_anchor_jog_mode_is_not_checked(self) -> None:
        jog_anchor = AxisConfig(
            "L8",
            "damiao",
            9,
            mst_id=25,
            p_max=12.5,
            v_max=30.0,
            t_max=10.0,
            role="anchor",
            anchor=AnchorConfig(mode="jog"),
        )
        items = rd.anchor_interlocks([jog_anchor], {})
        self.assertTrue(all(item.ok for item in items))

    # ---- 扭矩夹紧的锚点：按状态判定，不按位置 ----
    def _torque_report(
        self,
        status: ClampStatus | None,
        *,
        pose: float = 15.0,
    ) -> rd.ReadinessReport:
        return rd.check_readiness(
            connected=True,
            estop=False,
            axes=[_TORQUE_ANCHOR],
            online={"L0": True},
            errors={"L0": ()},
            pose={"L0": pose},
            clamps={"L0": status} if status is not None else None,
        )

    def test_torque_clamp_done_is_ready_even_at_other_position(self) -> None:
        status = ClampStatus(
            phase="done", torque_nm=1.7, final_torque_nm=1.7, travel_deg=61.0
        )
        report = self._torque_report(status, pose=2.0)
        self.assertTrue(report.ready, report.as_text())
        self.assertIn("1.70", report.as_text())

    def test_torque_clamp_done_with_low_torque_is_still_ready(self) -> None:
        """现场规则：扭矩小了不报警、不拦；只有大了才提醒。"""
        status = ClampStatus(
            phase="done_loose", torque_nm=0.2, final_torque_nm=0.2, travel_deg=55.0
        )
        report = self._torque_report(status)
        self.assertTrue(report.ready, report.as_text())
        self.assertIn("偏低", report.as_text())

    def test_torque_clamp_in_progress_blocks(self) -> None:
        status = ClampStatus(phase="backoff", torque_nm=2.4, travel_deg=64.0)
        report = self._torque_report(status)
        self.assertFalse(report.ready)
        self.assertIn("正在", report.as_text())

    def test_torque_clamp_failed_blocks_with_reason(self) -> None:
        status = ClampStatus(
            phase="failed",
            reason="异常锁紧：从松开位只转了 20°",
            torque_nm=3.1,
        )
        report = self._torque_report(status)
        self.assertFalse(report.ready)
        self.assertIn("异常锁紧", report.as_text())

    def test_torque_clamp_cancelled_blocks(self) -> None:
        status = ClampStatus(phase="cancelled", reason="手动保持")
        report = self._torque_report(status)
        self.assertFalse(report.ready)
        self.assertIn("取消", report.as_text())

    def test_torque_clamp_without_status_falls_back_to_position(self) -> None:
        report = self._torque_report(None, pose=15.0)
        self.assertTrue(report.ready, report.as_text())
        self.assertIn("本次还没用扭矩夹过", report.as_text())
        report = self._torque_report(None, pose=0.0)
        self.assertFalse(report.ready)
        self.assertIn("本次还没用扭矩夹过", report.as_text())

    def test_limits_from_axes(self) -> None:
        limits = rd.limits_from_axes([_JOINT, _JOINT2])
        self.assertEqual(limits, {"J1": (-90.0, 90.0)})


class TestTeachProbe(unittest.TestCase):
    def test_backdrivable(self) -> None:
        report = tp.compare({"J1": 0.0, "J2": 0.0}, {"J1": 10.0, "J2": 0.0})
        self.assertTrue(report.can_teach)
        self.assertEqual(report.backdrivable, ("J1",))
        self.assertEqual(report.stuck, ("J2",))
        self.assertIn("可以拖动示教", report.summary())

    def test_nothing_moved(self) -> None:
        report = tp.compare({"J1": 0.0}, {"J1": 0.5})
        self.assertFalse(report.can_teach)
        self.assertIn("不建议", report.summary())

    def test_no_feedback(self) -> None:
        report = tp.compare({"J1": 0.0}, {})
        self.assertEqual(report.no_feedback, ("J1",))
        self.assertIn("无反馈", report.as_text())

    def test_threshold_edges(self) -> None:
        below = tp.compare({"J1": 0.0}, {"J1": 1.9})
        above = tp.compare({"J1": 0.0}, {"J1": 2.1})
        self.assertEqual(below.stuck, ("J1",))
        self.assertEqual(above.backdrivable, ("J1",))

    def test_json_shape(self) -> None:
        payload = tp.compare({"J1": 0.0}, {"J1": 5.0}).to_json()
        self.assertEqual(payload["axes"][0]["verdict"], "backdrivable")


if __name__ == "__main__":
    unittest.main()
