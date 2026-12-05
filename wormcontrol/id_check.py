"""CAN 仲裁 ID 冲突校验（``host2`` 第二代实现）。

两个厂商各自占用的**全套**仲裁 ID（公式写死在 ``host/`` 里，重写不得改动）：

============  ==========================================  ==============================
厂商          占用                                                     来源
============  ==========================================  ==============================
鑫械技        ``tx_id = 0x140 + id``（主机→电机）           PDF V3.8 §1.1.2
鑫械技        ``rx_id = 0x240 + id``（电机→主机）           PDF V3.8 §1.1.2
达妙          ``MIT = motor_id``（ESC 原值，不加偏移）       damiao-notes.md §5
达妙          ``VEL = 0x200 + id``（速度模式命令）           damiao-notes.md §3
达妙          ``POS_VEL = 0x100 + id``（位置速度模式命令）   damiao-notes.md §3
达妙          ``MST = mst_id``（反馈 ID，恒等映射）          damiao-notes.md §3
============  ==========================================  ==============================

同一总线上任一**完整 11 位**仲裁 ID 被两处及以上占用即视为冲突——真机症状是两颗电机
同时动或者干脆都不应答，而且从报错上完全看不出原因，所以必须在**加载配置的阶段**
就拦下来（:func:`wormcontrol.hub.hub.load_axis_configs` 会把它转成 ``MotorHubConfigError``）。

为什么公式直接写在本模块
------------------------
第一代是从 ``host.drivers.xinxieji`` / ``host.drivers.damiao`` import ``tx_id`` 等
函数的；第二代这两家的 ``tx_id`` / ``rx_id`` / ``vel_tx_id`` / ``pos_vel_tx_id``
仍然对外导出（测试直接 import 它们），但本模块改用**本地纯算术**表达同一份公式：

- 这几个函数是**纯粹的整数偏移**，没有任何状态或依赖，放在这里与放在驱动里等价；
- 驱动层（``host2/drivers/**``）在重构中是并行交付的，校验模块先落地也不能因此
  阻断自己的验证——少一条 import 边，``python host2/tests/test_id_check.py``
  就不必等驱动齐备；
- 公式来源已在上面表格里逐条标注，一旦真要改协议，两处都会被 review 看到。

本模块**只做校验**：不读文件、不碰总线、不 import PySide6 / can / serial。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from wormcontrol.models import AxisConfig

__all__ = [
    "CanIdClaim",
    "IdConflictError",
    "collect_can_id_claims",
    "find_id_conflicts",
    "check_axis_ids",
]

# ---- 编号公式（规格书 §1.3，写死） ----
_XXJ_TX_BASE = 0x140
"""鑫械技 TX（主机→电机）基址：``0x140 + motor_id``。"""

_XXJ_RX_BASE = 0x240
"""鑫械技 RX（电机→主机）基址：``0x240 + motor_id``。"""

_DM_VEL_BASE = 0x200
"""达妙速度模式（VEL）命令基址：``0x200 + esc_id``。"""

_DM_POS_VEL_BASE = 0x100
"""达妙位置速度模式（POS_VEL）命令基址：``0x100 + esc_id``。"""


@dataclass(frozen=True)
class CanIdClaim:
    """某轴对某个仲裁 ID 的占用声明（校验与报错文案的最小单元）。"""

    arb_id: int
    axis_name: str
    vendor: str
    role: str  # 取值见下：TX / RX / MIT / VEL / POS_VEL / MST


class IdConflictError(ValueError):
    """轴配置 CAN ID 冲突；``conflicts`` 为可读错误行列表（界面直接展示）。"""

    def __init__(self, conflicts: Sequence[str]) -> None:
        self.conflicts = list(conflicts)
        msg = "CAN ID 冲突：\n" + "\n".join(f"  - {c}" for c in self.conflicts)
        super().__init__(msg)


def collect_can_id_claims(axes: Iterable[AxisConfig]) -> list[CanIdClaim]:
    """按协议公式收集各轴占用的全部仲裁 ID（顺序 = 传入轴顺序）。"""
    claims: list[CanIdClaim] = []
    for axis in axes:
        if axis.vendor == "xinxieji":
            mid = int(axis.motor_id)
            # 鑫械技只用两个口：写/读分别固定偏移，与电机内部 ID 无关。
            claims.append(CanIdClaim(_XXJ_TX_BASE + mid, axis.name, axis.vendor, "TX"))
            claims.append(CanIdClaim(_XXJ_RX_BASE + mid, axis.name, axis.vendor, "RX"))
        elif axis.vendor == "damiao":
            mid = int(axis.motor_id)
            if axis.mst_id is None:
                # 缺 mst_id 时不可"跳过 MST 继续校验"——那样会把真正的冲突放过去。
                raise ValueError(
                    f"轴 {axis.name}（damiao）缺少 mst_id，无法做 ID 冲突校验"
                )
            # MIT 用 ESC 原值本身发，不叠加偏移；MST 反馈的 arb 就是 mst_id。
            claims.append(CanIdClaim(mid, axis.name, axis.vendor, "MIT"))
            claims.append(
                CanIdClaim(_DM_VEL_BASE + mid, axis.name, axis.vendor, "VEL")
            )
            claims.append(
                CanIdClaim(_DM_POS_VEL_BASE + mid, axis.name, axis.vendor, "POS_VEL")
            )
            claims.append(
                CanIdClaim(int(axis.mst_id), axis.name, axis.vendor, "MST")
            )
        else:
            raise ValueError(f"轴 {axis.name} 未知 vendor：{axis.vendor!r}")
    return claims


def find_id_conflicts(axes: Iterable[AxisConfig]) -> list[str]:
    """返回冲突描述列表（按仲裁 ID 升序）；无冲突返回 ``[]``，**不抛异常**。

    判定规则：同一完整 11 位 ``arb_id`` 被 ≥2 个 claim 占用即记一条。
    文案格式（界面/日志逐字依赖）::

        0x241(577) 被多处占用：J1(xinxieji.RX) / L0(damiao.VEL)

    已知限制（**必须保留现状，不许顺手"修好"**）
    --------------------------------------------
    达妙电机匹配命令时**只看 CAN ID 低 8 位**（``damiao-notes.md:72``：``0x200+id``
    与 ``id`` 的低 8 位相同），因此 ESC 相差 ``0x100`` / ``0x200`` 的两颗达妙
    （低 8 位相同）理论上会互相串；而这里按完整 11 位比较，**检不出**这种混叠。
    默认表 ESC=8/9 不受影响，README 第 219-221 行把它列为"已知未修"项：
    要改必须同时新增测试并另立任务，本模块范围内不做。
    """
    by_id: dict[int, list[CanIdClaim]] = defaultdict(list)
    for claim in collect_can_id_claims(axes):
        by_id[claim.arb_id].append(claim)

    conflicts: list[str] = []
    for arb_id in sorted(by_id.keys()):
        group = by_id[arb_id]
        if len(group) < 2:
            continue
        parts = [f"{c.axis_name}({c.vendor}.{c.role})" for c in group]
        conflicts.append(
            f"0x{arb_id:03X}({arb_id}) 被多处占用：{' / '.join(parts)}"
        )
    return conflicts


def check_axis_ids(axes: Sequence[AxisConfig]) -> None:
    """校验轴表 CAN ID；有冲突则抛 :class:`IdConflictError`（含明确列表）。"""
    conflicts = find_id_conflicts(axes)
    if conflicts:
        raise IdConflictError(conflicts)
