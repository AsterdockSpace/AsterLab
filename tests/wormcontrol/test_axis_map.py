"""M22：轴映射会话 + 落盘自测（无硬件）。

覆盖：
- AxisMapSession.assign / 会话内冲突
- 建议目标不算已映射
- apply_to_config：合法写入 tmp；冲突不写文件
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

# 允许 `python3 tests/test_axis_map.py` 直接跑（仓库根加入 path）
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from wormcontrol.axis_map import (
    AxisMapError,
    AxisMapSession,
    apply_to_config,
)
from wormcontrol.id_check import IdConflictError


def _minimal_config_doc(
    *,
    j1_id: int = 1,
    j2_id: int = 2,
    l0_esc: int = 8,
    l0_mst: int = 24,
) -> dict:
    """构造可落盘的最小九轴 config（字段对齐 host/config.json）。"""
    return {
        "bitrate": 1000000,
        "lock_hz": 50.0,
        "axes": [
            {
                "name": "L0",
                "vendor": "damiao",
                "motor_id": l0_esc,
                "mst_id": l0_mst,
                "p_max": 12.5,
                "v_max": 30.0,
                "t_max": 10.0,
            },
            {"name": "J1", "vendor": "xinxieji", "motor_id": j1_id},
            {"name": "J2", "vendor": "xinxieji", "motor_id": j2_id},
            {"name": "J3", "vendor": "xinxieji", "motor_id": 3},
            {"name": "J4", "vendor": "xinxieji", "motor_id": 4},
            {"name": "J5", "vendor": "xinxieji", "motor_id": 5},
            {"name": "J6", "vendor": "xinxieji", "motor_id": 6},
            {"name": "J7", "vendor": "xinxieji", "motor_id": 7},
            {
                "name": "L8",
                "vendor": "damiao",
                "motor_id": 9,
                "mst_id": 25,
                "p_max": 12.5,
                "v_max": 30.0,
                "t_max": 10.0,
            },
        ],
    }


def _write_tmp_config(td: str, doc: dict) -> Path:
    path = Path(td) / "config.json"
    path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


class TestAxisMapSessionAssign(unittest.TestCase):
    """assign 记入实际 ID；会话内冲突不写入。"""

    def test_assign_records_actual_ids(self) -> None:
        session = AxisMapSession()
        m = session.assign("J1", "xinxieji", 1)
        self.assertTrue(session.is_mapped("J1"))
        self.assertEqual(m.axis_name, "J1")
        self.assertEqual(m.vendor, "xinxieji")
        self.assertEqual(m.motor_id, 1)
        self.assertIsNone(m.mst_id)
        got = session.get_mapping("J1")
        self.assertIsNotNone(got)
        assert got is not None
        self.assertEqual(got.motor_id, 1)

    def test_assign_damiao_requires_mst(self) -> None:
        session = AxisMapSession()
        with self.assertRaises(AxisMapError):
            session.assign("L0", "damiao", 8)  # 缺 mst_id
        self.assertFalse(session.is_mapped("L0"))

        m = session.assign("L0", "damiao", 8, mst_id=24)
        self.assertTrue(session.is_mapped("L0"))
        self.assertEqual(m.mst_id, 24)

    def test_session_conflict_does_not_map(self) -> None:
        """两台鑫械技同 motor_id → IdConflictError，后一台不入表。"""
        session = AxisMapSession()
        session.assign("J1", "xinxieji", 1)
        with self.assertRaises(IdConflictError) as ctx:
            session.assign("J2", "xinxieji", 1)
        self.assertTrue(ctx.exception.conflicts)
        self.assertTrue(session.is_mapped("J1"))
        self.assertFalse(session.is_mapped("J2"))
        self.assertIsNone(session.get_mapping("J2"))
        self.assertEqual(len(session.mapped_list()), 1)

    def test_would_conflict_preview_without_mutating(self) -> None:
        session = AxisMapSession()
        session.assign("J1", "xinxieji", 1)
        conflicts = session.would_conflict("J2", "xinxieji", 1)
        self.assertTrue(conflicts)
        self.assertFalse(session.is_mapped("J2"))
        # 可映射预检应为空
        self.assertEqual(session.would_conflict("J2", "xinxieji", 2), [])

    def test_reassign_same_axis_ok(self) -> None:
        """同一轴覆盖映射：先排除旧值再验，允许改 ID。"""
        session = AxisMapSession()
        session.assign("J1", "xinxieji", 1)
        m = session.assign("J1", "xinxieji", 9)
        self.assertEqual(m.motor_id, 9)
        self.assertEqual(session.get_mapping("J1").motor_id, 9)  # type: ignore[union-attr]


class TestSuggestedTargetsNotMapped(unittest.TestCase):
    """建议目标可改，但不算已映射。"""

    def test_default_targets_exist_but_not_mapped(self) -> None:
        session = AxisMapSession()
        t1 = session.get_target("J1")
        self.assertEqual(t1.vendor, "xinxieji")
        self.assertEqual(t1.motor_id, 1)
        t6 = session.get_target("J6")
        self.assertEqual(t6.vendor, "xinxieji")
        self.assertEqual(t6.motor_id, 6)
        l0 = session.get_target("L0")
        self.assertEqual(l0.vendor, "damiao")
        self.assertEqual(l0.motor_id, 8)
        self.assertEqual(l0.mst_id, 24)

        for name in ("L0", "J1", "J2", "J3", "J4", "J5", "J6", "J7", "L8"):
            self.assertFalse(session.is_mapped(name))
        self.assertEqual(session.mapped_list(), [])

    def test_set_target_does_not_map(self) -> None:
        session = AxisMapSession()
        session.set_target("J2", "xinxieji", 5)
        self.assertEqual(session.get_target("J2").motor_id, 5)
        self.assertFalse(session.is_mapped("J2"))
        self.assertIsNone(session.get_mapping("J2"))
        # 建议冲突也不进已映射；assign 才检测
        session.set_target("J1", "xinxieji", 5)
        self.assertFalse(session.is_mapped("J1"))
        self.assertEqual(session.mapped_list(), [])

    def test_out_of_range_ids_rejected(self) -> None:
        """区间外的 ID 不许写进 config（以前只查类型，能存 motor_id=99）。"""
        session = AxisMapSession()
        with self.assertRaises(AxisMapError):
            session.set_target("J2", "xinxieji", 99)
        with self.assertRaises(AxisMapError):
            session.set_target("J2", "xinxieji", 0)
        with self.assertRaises(AxisMapError):
            session.set_target("J2", "damiao", 8, mst_id=0x800)
        # 边界值可用
        session.set_target("J2", "xinxieji", 32)
        session.set_target("L0", "damiao", 8, mst_id=0x7FF)

    def test_target_not_used_in_conflict_check(self) -> None:
        """已有建议 J1→1，但未 assign 时，assign J2=1 应成功（建议不参与）。"""
        session = AxisMapSession()
        self.assertEqual(session.get_target("J1").motor_id, 1)
        m = session.assign("J2", "xinxieji", 1)
        self.assertEqual(m.motor_id, 1)
        self.assertTrue(session.is_mapped("J2"))
        self.assertFalse(session.is_mapped("J1"))


class TestApplyToConfig(unittest.TestCase):
    """合法写入 tmp；冲突 / 空会话不落盘。"""

    def test_apply_writes_valid_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = _write_tmp_config(td, _minimal_config_doc(j1_id=1))
            before = path.read_text(encoding="utf-8")

            session = AxisMapSession()
            # 把 J1 从 1 改成 11（实读/写回语义：测试里直接赋实际值）
            session.assign("J1", "xinxieji", 11)
            merged = apply_to_config(session, path)

            after = path.read_text(encoding="utf-8")
            self.assertNotEqual(before, after)
            doc = json.loads(after)
            j1 = next(a for a in doc["axes"] if a["name"] == "J1")
            self.assertEqual(j1["motor_id"], 11)
            self.assertEqual(j1["vendor"], "xinxieji")
            # bitrate / lock_hz 保持
            self.assertEqual(doc["bitrate"], 1000000)
            self.assertEqual(doc["lock_hz"], 50.0)
            # 返回值含合并后的 J1
            by_name = {a.name: a for a in merged}
            self.assertEqual(by_name["J1"].motor_id, 11)
            # 临时旁路文件不应残留
            self.assertFalse((path.with_name(path.name + ".axis_map.tmp")).exists())

    def test_apply_damiao_mapping_preserves_limits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = _write_tmp_config(td, _minimal_config_doc())
            session = AxisMapSession()
            session.assign("L0", "damiao", 10, mst_id=26)
            apply_to_config(session, path)
            doc = json.loads(path.read_text(encoding="utf-8"))
            l0 = next(a for a in doc["axes"] if a["name"] == "L0")
            self.assertEqual(l0["motor_id"], 10)
            self.assertEqual(l0["mst_id"], 26)
            self.assertEqual(l0["p_max"], 12.5)
            self.assertEqual(l0["v_max"], 30.0)
            self.assertEqual(l0["t_max"], 10.0)

    def test_conflict_does_not_write_file(self) -> None:
        """映射后与 config 未映射轴撞 CAN → 不写文件，原文不变。"""
        with tempfile.TemporaryDirectory() as td:
            # 基线 J2 已是 motor_id=2
            path = _write_tmp_config(td, _minimal_config_doc(j2_id=2))
            before = path.read_text(encoding="utf-8")
            mtime_before = path.stat().st_mtime_ns

            session = AxisMapSession()
            # 只映射 J1=2 → 合并后与基线 J2 冲突
            session.assign("J1", "xinxieji", 2)

            with self.assertRaises(IdConflictError) as ctx:
                apply_to_config(session, path)
            self.assertTrue(ctx.exception.conflicts)

            after = path.read_text(encoding="utf-8")
            self.assertEqual(after, before)
            self.assertEqual(path.stat().st_mtime_ns, mtime_before)
            self.assertFalse((path.with_name(path.name + ".axis_map.tmp")).exists())

    def test_empty_session_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = _write_tmp_config(td, _minimal_config_doc())
            before = path.read_text(encoding="utf-8")
            session = AxisMapSession()
            # 只有建议、无 assign
            session.set_target("J1", "xinxieji", 9)
            with self.assertRaises(AxisMapError) as ctx:
                apply_to_config(session, path)
            self.assertIn("没有已映射", str(ctx.exception))
            self.assertEqual(path.read_text(encoding="utf-8"), before)

    def test_session_method_apply_to_config(self) -> None:
        """实例方法与模块函数等价。"""
        with tempfile.TemporaryDirectory() as td:
            path = _write_tmp_config(td, _minimal_config_doc(j1_id=1))
            session = AxisMapSession()
            session.assign("J1", "xinxieji", 10)
            merged = session.apply_to_config(path)
            doc = json.loads(path.read_text(encoding="utf-8"))
            j1 = next(a for a in doc["axes"] if a["name"] == "J1")
            self.assertEqual(j1["motor_id"], 10)
            self.assertEqual(merged[0].name, "L0")
            self.assertEqual(merged[1].name, "J1")


if __name__ == "__main__":
    unittest.main()
