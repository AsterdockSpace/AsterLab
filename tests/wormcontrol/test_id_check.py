"""T20：CAN ID 冲突校验自测（无硬件）。

默认 host/config.json 应通过；构造冲突表应失败并带明确列表。
"""

from __future__ import annotations

import unittest
from pathlib import Path

from wormcontrol.id_check import IdConflictError, check_axis_ids, find_id_conflicts
from wormcontrol.models import AxisConfig
from wormcontrol.hub.hub import MotorHubConfigError, default_config_path, load_axis_configs


def _default_axes() -> list[AxisConfig]:
    """默认九轴：L0/L8 达妙，J1–J7 鑫械技。"""
    return [
        AxisConfig(
            "L0", "damiao", 8, mst_id=24, p_max=12.5, v_max=30.0, t_max=10.0
        ),
        AxisConfig("J1", "xinxieji", 1),
        AxisConfig("J2", "xinxieji", 2),
        AxisConfig("J3", "xinxieji", 3),
        AxisConfig("J4", "xinxieji", 4),
        AxisConfig("J5", "xinxieji", 5),
        AxisConfig("J6", "xinxieji", 6),
        AxisConfig("J7", "xinxieji", 7),
        AxisConfig(
            "L8", "damiao", 9, mst_id=25, p_max=12.5, v_max=30.0, t_max=10.0
        ),
    ]


class TestIdCheck(unittest.TestCase):
    def test_default_section4_passes(self) -> None:
        """默认九轴 ID 表应无冲突。"""
        conflicts = find_id_conflicts(_default_axes())
        self.assertEqual(conflicts, [])
        check_axis_ids(_default_axes())  # 不抛即通过

    def test_default_config_json_passes(self) -> None:
        """真实 host/config.json 经 Hub 加载路径也应通过 ID 校验。"""
        path = default_config_path()
        self.assertTrue(path.is_file(), f"缺少默认配置：{path}")
        axes, _, _ = load_axis_configs(path)
        self.assertEqual(len(axes), 9)
        self.assertEqual([a.name for a in axes], [
            "L0", "J1", "J2", "J3", "J4", "J5", "J6", "J7", "L8",
        ])
        self.assertEqual(find_id_conflicts(axes), [])

    def test_damiao_vel_collides_xinxieji_rx(self) -> None:
        """达妙 VEL=0x200+id 与鑫械技 RX=0x240+id 重叠时应失败。

        J1 RX = 0x241；达妙 id=0x41 → VEL=0x241。
        """
        axes = _default_axes()
        axes[0] = AxisConfig(
            "L0",
            "damiao",
            0x41,
            mst_id=24,
            p_max=12.5,
            v_max=30.0,
            t_max=10.0,
        )
        conflicts = find_id_conflicts(axes)
        self.assertTrue(conflicts, "应检出冲突")
        self.assertTrue(
            any("0x241" in c for c in conflicts),
            f"应点名 0x241，实际：{conflicts}",
        )
        with self.assertRaises(IdConflictError) as ctx:
            check_axis_ids(axes)
        self.assertTrue(ctx.exception.conflicts)

    def test_damiao_mst_collides_xinxieji_tx(self) -> None:
        """达妙 MST 与鑫械技 TX 重叠：J1 TX=0x141，mst_id=0x141。"""
        axes = _default_axes()
        axes[0] = AxisConfig(
            "L0",
            "damiao",
            8,
            mst_id=0x141,
            p_max=12.5,
            v_max=30.0,
            t_max=10.0,
        )
        with self.assertRaises(IdConflictError) as ctx:
            check_axis_ids(axes)
        self.assertTrue(any("0x141" in c for c in ctx.exception.conflicts))

    def test_hub_load_fails_on_conflict(self) -> None:
        """冲突 config 经 load_axis_configs 应抛 MotorHubConfigError。"""
        import json
        import tempfile

        bad = {
            "bitrate": 1000000,
            "lock_hz": 50,
            "axes": [
                {"name": "J1", "vendor": "xinxieji", "motor_id": 1},
                {
                    "name": "L0",
                    "vendor": "damiao",
                    "motor_id": 0x41,
                    "mst_id": 24,
                    "p_max": 12.5,
                    "v_max": 30.0,
                    "t_max": 10.0,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad_config.json"
            path.write_text(
                json.dumps(bad, ensure_ascii=False), encoding="utf-8"
            )
            with self.assertRaises(MotorHubConfigError) as ctx:
                load_axis_configs(path)
            self.assertIn("冲突", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
