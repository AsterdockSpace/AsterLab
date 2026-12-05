"""轴映射会话（内存表）+ 校验通过后的原子落盘（第二代重写）。

本模块只维护两样东西，且刻意分开：

1. **目标建议 ID**（向导默认值 / 用户手改的计划值）——随便改，但**不算已映射**；
2. **已映射**——必须是「实读」或「写后读回」拿到的真实 ``motor_id`` / ``mst_id``。

红线（``docs/compose/电机ID映射.md`` 硬红线 1–3 与第一代 ``host/axis_map.py``）：

- 没有读回的目标 ID **不得**当成已映射；本模块不存在任何"回落建议值"的分支。
- 落盘前先做 ``id_check``：会话内冲突、或与 config 里未映射轴撞仲裁 ID → 抛
  ``IdConflictError``，且**一个字节都不写**（连 ``.tmp`` 都不创建，测试会查 mtime）。
- 写盘用「同目录临时文件 + ``replace``」，避免异常/断电留下半截 JSON。
- 区间校验：鑫械技 CAN ID ``1..32``；达妙 MST/ESC ``0..0x7FF``（``damiao-notes.md`` §9.1）。
  只查类型的话能把 ``motor_id=99`` 写进 config —— 运行期 ``tx_id()`` 不做范围检查，
  收发 ID 会溢出到别家 ID 带上。

默认目标表对照 ``host2/config.json``（也是施工单 §3.3 的"以实现为准"版本）：
L0/L8 达妙、J1–J7 鑫械技。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

from wormcontrol.id_check import IdConflictError, check_axis_ids, find_id_conflicts
from wormcontrol.models import AxisConfig, Vendor
from wormcontrol.hub.hub import default_config_path, load_axis_configs

__all__ = [
    "DEFAULT_AXIS_NAMES",
    "DEFAULT_TARGET_SUGGESTIONS",
    "DEFAULT_DAMIAO_LIMITS",
    "TargetSuggestion",
    "AxisMapping",
    "AxisMapError",
    "AxisMapSession",
    "merge_mappings_into_axes",
    "axis_config_to_json_dict",
    "build_config_document",
    "apply_to_config",
]

DEFAULT_AXIS_NAMES: tuple[str, ...] = (
    "L0",
    "J1",
    "J2",
    "J3",
    "J4",
    "J5",
    "J6",
    "J7",
    "L8",
)
"""默认九轴名；向导下拉框与建议表都按这个顺序（顺序即界面顺序）。"""

# 与 host2/config.json 的达妙默认限位一致；只有在基线没有可继承值时使用
DEFAULT_DAMIAO_LIMITS: tuple[float, float, float] = (12.5, 30.0, 10.0)

# 物理合法区间：鑫械技 CAN ID 1..32（0x240+id 反解口径）；达妙 MST/ESC 手册 [0, 0x7FF]
XXJ_ID_MIN, XXJ_ID_MAX = 1, 32
DM_ID_MIN, DM_ID_MAX = 0, 0x7FF


@dataclass(frozen=True)
class TargetSuggestion:
    """某轴"计划写入 / 建议使用"的 ID —— 未经读回验证，不许当已映射。"""

    vendor: Vendor
    motor_id: int
    mst_id: Optional[int] = None


# L0/L8 达妙（8/mst24、9/mst25）；J1–J7 鑫械技 1–7
DEFAULT_TARGET_SUGGESTIONS: Mapping[str, TargetSuggestion] = {
    "L0": TargetSuggestion("damiao", 8, mst_id=24),
    "J1": TargetSuggestion("xinxieji", 1),
    "J2": TargetSuggestion("xinxieji", 2),
    "J3": TargetSuggestion("xinxieji", 3),
    "J4": TargetSuggestion("xinxieji", 4),
    "J5": TargetSuggestion("xinxieji", 5),
    "J6": TargetSuggestion("xinxieji", 6),
    "J7": TargetSuggestion("xinxieji", 7),
    "L8": TargetSuggestion("damiao", 9, mst_id=25),
}


@dataclass(frozen=True)
class AxisMapping:
    """会话内"已确认"的映射；ID 必须来自实读 / 写后读回。"""

    axis_name: str
    vendor: Vendor
    motor_id: int
    mst_id: Optional[int] = None

    def to_axis_config(self) -> AxisConfig:
        """转成 ``id_check`` 用得上的 ``AxisConfig``（不含落盘用的限位字段）。"""
        return AxisConfig(
            name=self.axis_name,
            vendor=self.vendor,
            motor_id=self.motor_id,
            mst_id=self.mst_id,
        )


class AxisMapError(ValueError):
    """映射会话的业务错误（参数非法、空会话等）；冲突见 ``IdConflictError``。"""


class AxisMapSession:
    """一次「挨个接电机 → 读/写 → 映射」向导的内存表。

    - ``set_target`` / ``get_target``：只动"计划值"，**不**进入已映射集合；
    - ``assign``：记入**实际** ID，并与会话内其它已映射轴做 CAN 冲突检测；
    - ``apply_to_config``：把已映射写进 config.json（先 id_check，冲突不落盘）。
    """

    def __init__(
        self,
        *,
        default_targets: Optional[Mapping[str, TargetSuggestion]] = None,
    ) -> None:
        src = (
            default_targets
            if default_targets is not None
            else DEFAULT_TARGET_SUGGESTIONS
        )
        # 逐条重建：不共享调用方传进来的对象，避免外部改到会话内部状态
        self._targets: Dict[str, TargetSuggestion] = {
            name: TargetSuggestion(t.vendor, t.motor_id, t.mst_id)
            for name, t in src.items()
        }
        self._mapped: Dict[str, AxisMapping] = {}

    # —— 目标建议（计划值；未读回 ≠ 已映射）——

    def get_target(self, axis_name: str) -> TargetSuggestion:
        """取某轴当前建议目标 ID；没有记录则抛 ``AxisMapError``。"""
        try:
            return self._targets[axis_name]
        except KeyError as exc:
            raise AxisMapError(f"轴 {axis_name!r} 没有目标建议 ID") from exc

    def set_target(
        self,
        axis_name: str,
        vendor: Vendor,
        motor_id: int,
        mst_id: Optional[int] = None,
    ) -> None:
        """写入/覆盖"计划写入的目标 ID"。

        本方法**不会**把该轴标成已映射，也**不会**用这个值去填 ``motor_id``
        冒充读成功——目标与实测在类型上就是两份数据。
        """
        _validate_ids(vendor, motor_id, mst_id, where=f"目标建议 {axis_name}")
        self._targets[axis_name] = TargetSuggestion(vendor, motor_id, mst_id)

    def all_targets(self) -> dict[str, TargetSuggestion]:
        """返回建议目标的快照副本。"""
        return dict(self._targets)

    # —— 已映射（只认真实 ID）——

    def is_mapped(self, axis_name: str) -> bool:
        return axis_name in self._mapped

    def get_mapping(self, axis_name: str) -> Optional[AxisMapping]:
        return self._mapped.get(axis_name)

    def mapped_list(self) -> list[AxisMapping]:
        """已映射轴列表（按轴名排序，稳定可测、文案顺序一致）。"""
        return [self._mapped[k] for k in sorted(self._mapped.keys())]

    def mapped_configs(self) -> list[AxisConfig]:
        """已映射轴转成 ``AxisConfig`` 列表，供冲突检测 / 落盘复用。"""
        return [m.to_axis_config() for m in self.mapped_list()]

    def clear_mapping(self, axis_name: str) -> None:
        """从已映射表移除某轴；目标建议保持不动。"""
        self._mapped.pop(axis_name, None)

    def assign(
        self,
        axis_name: str,
        vendor: Vendor,
        motor_id: int,
        mst_id: Optional[int] = None,
    ) -> AxisMapping:
        """确认映射，记录**实际** ``motor_id`` / ``mst_id``。

        调用方必须传实读或写后读回的值；本方法**不**回落到目标建议。
        与其它已映射轴冲突时抛 ``IdConflictError``，且本轴不写入。
        """
        if not axis_name:
            raise AxisMapError("轴名不能为空")
        _validate_ids(vendor, motor_id, mst_id, where=f"映射 {axis_name}")

        candidate = AxisMapping(
            axis_name=axis_name,
            vendor=vendor,
            motor_id=motor_id,
            mst_id=mst_id,
        )

        # 先排除本轴旧映射，这样"同一轴改 ID"不会被自己的旧值挡住
        others = [
            m.to_axis_config()
            for name, m in self._mapped.items()
            if name != axis_name
        ]
        trial = others + [candidate.to_axis_config()]
        conflicts = find_id_conflicts(trial)
        if conflicts:
            raise IdConflictError(conflicts)
        # 再跑一次 check：保证任何冲突都以 IdConflictError 抛出（类型统一）
        check_axis_ids(trial)

        self._mapped[axis_name] = candidate
        return candidate

    def would_conflict(
        self,
        axis_name: str,
        vendor: Vendor,
        motor_id: int,
        mst_id: Optional[int] = None,
    ) -> list[str]:
        """预检：现在 ``assign`` 这些实际 ID 会有哪些冲突（空列表 = 可映射）。

        不修改会话状态；**目标建议不参与**冲突计算（只有实测 ID 才算占用总线）。
        """
        _validate_ids(vendor, motor_id, mst_id, where=f"预检 {axis_name}")
        others = [
            m.to_axis_config()
            for name, m in self._mapped.items()
            if name != axis_name
        ]
        trial = others + [
            AxisConfig(axis_name, vendor, motor_id, mst_id=mst_id)
        ]
        return find_id_conflicts(trial)

    def apply_to_config(
        self,
        config_path: Optional[Union[str, Path]] = None,
    ) -> list[AxisConfig]:
        """把本会话已映射轴应用到 ``config_path`` 并落盘（缺省 = ``host2/config.json``）。"""
        return apply_to_config(self, config_path)


def _validate_ids(
    vendor: Vendor,
    motor_id: int,
    mst_id: Optional[int],
    *,
    where: str,
) -> None:
    """类型 + 区间校验（写/映射路径唯一入口；加载路径不查区间，见 spec-hub §2.4）。"""
    if vendor not in ("xinxieji", "damiao"):
        raise AxisMapError(f"{where}：未知 vendor {vendor!r}")
    if not isinstance(motor_id, int) or isinstance(motor_id, bool):
        raise AxisMapError(f"{where}：motor_id 必须是 int，得到 {motor_id!r}")
    if vendor == "damiao" and mst_id is None:
        # 达妙反馈仲裁 ID 是独立寄存器，缺它就等于没有反馈来源 → 禁止缺省冒充
        raise AxisMapError(f"{where}：达妙必须提供实际 mst_id（禁止缺省冒充）")
    if vendor == "xinxieji" and mst_id is not None:
        raise AxisMapError(f"{where}：鑫械技不应带 mst_id")
    if mst_id is not None and (
        not isinstance(mst_id, int) or isinstance(mst_id, bool)
    ):
        raise AxisMapError(f"{where}：mst_id 必须是 int，得到 {mst_id!r}")

    if vendor == "xinxieji":
        if not (XXJ_ID_MIN <= motor_id <= XXJ_ID_MAX):
            raise AxisMapError(
                f"{where}：鑫械技 motor_id 须在 {XXJ_ID_MIN}..{XXJ_ID_MAX}，"
                f"得到 {motor_id!r}"
            )
    else:
        if not (DM_ID_MIN <= motor_id <= DM_ID_MAX):
            raise AxisMapError(
                f"{where}：达妙 motor_id(ESC) 须在 {DM_ID_MIN}..{DM_ID_MAX}，"
                f"得到 {motor_id!r}"
            )
        if mst_id is not None and not (DM_ID_MIN <= mst_id <= DM_ID_MAX):
            raise AxisMapError(
                f"{where}：达妙 mst_id 须在 {DM_ID_MIN}..{DM_ID_MAX}，"
                f"得到 {mst_id!r}"
            )


def merge_mappings_into_axes(
    base_axes: Sequence[AxisConfig],
    mappings: Sequence[AxisMapping],
) -> list[AxisConfig]:
    """把已映射的实际 ID 合并进基线轴表（未映射轴原样保留）。

    - 按 ``axis_name`` 匹配；映射指向 config 里不存在的轴 → ``AxisMapError``；
    - 输出顺序 = ``base_axes`` 原顺序（界面/文件顺序不能变）；
    - 达妙限位优先继承基线同轴，缺则整组回落 ``DEFAULT_DAMIAO_LIMITS``；
    - **不**把目标建议 ID 冒充成已映射。
    """
    if not base_axes:
        raise AxisMapError("基线轴表为空，无法合并映射")

    by_name = {m.axis_name: m for m in mappings}
    known = {a.name for a in base_axes}
    unknown = sorted(name for name in by_name if name not in known)
    if unknown:
        raise AxisMapError(f"映射轴不在 config 中：{', '.join(unknown)}")

    merged: list[AxisConfig] = []
    for axis in base_axes:
        mapping = by_name.get(axis.name)
        merged.append(axis if mapping is None else _apply_one_mapping(axis, mapping))
    return merged


def _apply_one_mapping(base: AxisConfig, mapping: AxisMapping) -> AxisConfig:
    """单轴：用映射的 vendor/motor_id/mst_id 覆盖，限位按厂家规则处理。"""
    if mapping.vendor == "xinxieji":
        # 鑫械技不吃 mst_id / 限位；带上反而和现有 JSON 结构不一致
        return AxisConfig(
            name=base.name,
            vendor="xinxieji",
            motor_id=mapping.motor_id,
            mst_id=None,
            p_max=None,
            v_max=None,
            t_max=None,
        )

    p_max, v_max, t_max = _damiao_limits_from_base(base)
    return AxisConfig(
        name=base.name,
        vendor="damiao",
        motor_id=mapping.motor_id,
        mst_id=mapping.mst_id,  # assign 已保证达妙必有 mst_id
        p_max=p_max,
        v_max=v_max,
        t_max=t_max,
    )


def _damiao_limits_from_base(base: AxisConfig) -> tuple[float, float, float]:
    """继承基线达妙限位；三个里缺任一就整组回落默认表（不做半组混搭）。"""
    if (
        base.p_max is not None
        and base.v_max is not None
        and base.t_max is not None
    ):
        return float(base.p_max), float(base.v_max), float(base.t_max)
    return DEFAULT_DAMIAO_LIMITS


def axis_config_to_json_dict(axis: AxisConfig) -> dict[str, Any]:
    """序列化单轴为 config.json 里 ``axes`` 的一项（**禁止**瞎编额外字段）。"""
    if axis.vendor == "xinxieji":
        return {
            "name": axis.name,
            "vendor": "xinxieji",
            "motor_id": axis.motor_id,
        }
    if axis.vendor == "damiao":
        if axis.mst_id is None:
            raise AxisMapError(
                f"轴 {axis.name}（damiao）缺少 mst_id，无法写入 config"
            )
        if axis.p_max is None or axis.v_max is None or axis.t_max is None:
            raise AxisMapError(
                f"轴 {axis.name}（damiao）缺少 p_max/v_max/t_max，无法写入 config"
            )
        return {
            "name": axis.name,
            "vendor": "damiao",
            "motor_id": axis.motor_id,
            "mst_id": axis.mst_id,
            "p_max": axis.p_max,
            "v_max": axis.v_max,
            "t_max": axis.t_max,
        }
    raise AxisMapError(f"轴 {axis.name}：未知 vendor {axis.vendor!r}")


def build_config_document(
    bitrate: int,
    lock_hz: float,
    axes: Sequence[AxisConfig],
) -> dict[str, Any]:
    """组装与现有 ``config.json`` 同结构的根对象（尚未落盘）。"""
    return {
        "bitrate": bitrate,
        "lock_hz": lock_hz,
        "axes": [axis_config_to_json_dict(a) for a in axes],
    }


def _resolve_config_path(
    config_path: Optional[Union[str, Path]],
) -> Path:
    """落盘路径解析：显式参数优先，缺省走 ``host2/config.json``（与 Hub 同一份）。"""
    if config_path is not None:
        return Path(config_path)
    return default_config_path()


def apply_to_config(
    session: AxisMapSession,
    config_path: Optional[Union[str, Path]] = None,
) -> list[AxisConfig]:
    """把会话已映射轴合并进 config，``id_check`` 通过后才写回 JSON。

    顺序即约束（失败路径必须全部发生在第一次写盘之前）：

    1. 空会话 → ``AxisMapError``，不写文件；
    2. 读现有 config（``load_axis_configs`` 只读 + 结构校验）；
    3. 合并 → ``find_id_conflicts`` / ``check_axis_ids``：冲突 → ``IdConflictError``，
       **不写文件**（磁盘内容与 mtime 都不许变，也不许留下 ``.tmp``）；
    4. 校验全过才写「临时文件 + replace」，异常时清掉临时文件再抛。

    只改已映射轴的 vendor/motor_id/mst_id（达妙含限位继承）；未映射轴与
    ``bitrate`` / ``lock_hz`` 保持原文件。返回合并后的完整轴表。
    """
    path = _resolve_config_path(config_path)
    mappings = session.mapped_list()
    if not mappings:
        raise AxisMapError("没有已映射轴，拒绝落盘（避免空会话覆盖 config）")

    base_axes, bitrate, lock_hz = load_axis_configs(path)
    merged = merge_mappings_into_axes(base_axes, mappings)

    conflicts = find_id_conflicts(merged)
    if conflicts:
        raise IdConflictError(conflicts)
    check_axis_ids(merged)

    doc = build_config_document(bitrate, lock_hz, merged)
    # 中文不转义、缩进 2、末尾一个换行：与现有 config.json 的手写风格一致
    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"

    tmp_path = path.with_name(path.name + ".axis_map.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(path)
    except OSError:
        if tmp_path.is_file():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return merged
