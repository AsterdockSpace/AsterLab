"""领域模型：轴配置、电机状态、厂商 / 模式 / 轴角色字面量。

本模块**只有数据结构与纯换算**：不 import PySide6、不 import can / usb、不碰文件。
界面、驱动、Hub、录制、示教、ID 向导全部共用这里的数据形状，因此字段名与顺序被
刻意固定。

**位置参数兼容红线**：``AxisConfig`` 的前 7 个位置参数是
``(name, vendor, motor_id, mst_id, p_max, v_max, t_max)`` —— 旧代码与测试按位置构造
（``AxisConfig("J1", "xinxieji", 1)``）。第三代新增的字段一律**带默认值放在后面**，
不许插到前面。

单位约定（第三代显式约定，换算统一走 :mod:`wormcontrol.core.units`）：

===========  ==========================  =========================
轴           位置                        速度
===========  ==========================  =========================
鑫械技        度（°）                     度每秒（dps）
达妙          弧度（rad）                 弧度每秒（rad/s）
逻辑角        度（°）                     —
===========  ==========================  =========================

**逻辑角**（第三代新增）：机械装配可能让某个关节"正方向装反"或"零点不在 0"，所以
对外展示、软限位、录制存盘、回放规划一律用**逻辑角（°）**：

    logical = (raw - zero_deg) * dir        # dir ∈ {+1, -1}
    raw     = logical * dir + zero_deg

``dir=1, zero_deg=0`` 时逻辑角恒等于原始角（与第二代行为完全一致）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal, Optional, Sequence, Tuple

Vendor = Literal["xinxieji", "damiao"]
"""厂商字面量：仅允许鑫械技 / 达妙。"""

MotorMode = Literal["idle", "velocity", "lock", "position", "released", "disabled", "unknown"]
"""运行模式：空闲 / 速度 / 锁定 / 位置到位 / 松力矩示教 / 失能关闭 / 未知。"""

AxisRole = Literal["joint", "anchor"]
"""轴角色：关节（连续运动）/ 锚点（固定或夹紧机构）。"""

AnchorMode = Literal["clamp", "jog"]
"""锚点控制方式：两态夹紧 / 当普通点动轴。"""

AnchorClampStyle = Literal["position", "torque"]
"""锚点夹紧方式：走固定夹紧位 / 按扭矩夹紧（达妙，见 config 的 clamp 小节）。"""

_VENDORS: Tuple[str, ...] = ("xinxieji", "damiao")
_MODES: Tuple[str, ...] = (
    "idle",
    "velocity",
    "lock",
    "position",
    "released",
    "disabled",
    "unknown",
)
_ROLES: Tuple[str, ...] = ("joint", "anchor")
_ANCHOR_MODES: Tuple[str, ...] = ("clamp", "jog")
_ANCHOR_CLAMP_STYLES: Tuple[str, ...] = ("position", "torque")


def _optional_float(value: object) -> Optional[float]:
    """JSON 里的可选数字：``None`` / bool / 非数 → ``None``。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class AnchorConfig:
    """锚点轴的行为参数（只对 ``role="anchor"`` 有意义）。

    ``mode="clamp"``：两个已学习的角度之间切换（夹紧位 / 松开位），按位置闭环走，
    到位后保持；容差 ``tol_deg`` 用于"就绪检查"判定"是不是真的夹紧了"。

    ``mode="jog"``：当普通点动轴用（带软限位），适用于"要沿导轨滑一段"的锚点。

    ``clamp_style``：``position`` = 原来的固定位置夹紧；``torque`` = 达妙按
    扭矩夹紧（快走/慢爬/到 N·m 停/回缩，参数在 ``config.clamp``），
    ``clamp_deg`` 退居"方向参考 + 已夹紧位置参考"。
    """

    mode: AnchorMode = "clamp"
    clamp_style: AnchorClampStyle = "position"
    clamp_deg: Optional[float] = None
    release_deg: Optional[float] = None
    speed_deg_s: float = 5.0
    tol_deg: float = 3.0

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": self.mode}
        if self.clamp_style != "position":
            out["clamp_style"] = self.clamp_style
        for key in ("clamp_deg", "release_deg"):
            value = getattr(self, key)
            if value is not None:
                out[key] = float(value)
        out["speed_deg_s"] = float(self.speed_deg_s)
        out["tol_deg"] = float(self.tol_deg)
        return out

    @classmethod
    def from_json(cls, raw: object) -> "AnchorConfig":
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError(f"anchor 配置须为对象，收到 {type(raw).__name__}")
        mode = raw.get("mode", "clamp")
        if mode not in _ANCHOR_MODES:
            raise ValueError(f"anchor.mode 仅允许 {_ANCHOR_MODES}，收到 {mode!r}")
        clamp_style = raw.get("clamp_style", "position")
        if clamp_style not in _ANCHOR_CLAMP_STYLES:
            raise ValueError(
                f"anchor.clamp_style 仅允许 {_ANCHOR_CLAMP_STYLES}，收到 {clamp_style!r}"
            )
        return cls(
            mode=mode,  # type: ignore[arg-type]
            clamp_style=clamp_style,  # type: ignore[arg-type]
            clamp_deg=_optional_float(raw.get("clamp_deg")),
            release_deg=_optional_float(raw.get("release_deg")),
            speed_deg_s=_optional_float(raw.get("speed_deg_s")) or 5.0,
            tol_deg=_optional_float(raw.get("tol_deg")) or 3.0,
        )

    def learned(self) -> bool:
        """夹紧位与松开位是否都已学习（clamp 模式下才需要）。"""
        return self.clamp_deg is not None and self.release_deg is not None


@dataclass
class AxisConfig:
    """单轴静态配置（对齐 ``config.json`` 里 ``axes`` 的一项）。

    ``mst_id`` / ``p_max`` / ``v_max`` / ``t_max`` 只对达妙有意义：
    前一个是反馈 ID，后三个是 MIT 定点映射与反馈解码的量程。

    第三代新增（全部带默认值，不影响旧构造方式）：

    - ``role``：关节 / 锚点；
    - ``desc``：给人看的关节说明（可为空，不参与任何计算）；
    - ``dir`` / ``zero_deg``：逻辑角换算（见模块 docstring）；
    - ``limit_deg``：逻辑角软限位 ``(min, max)``，``None`` 表示不限制；
    - ``jog_deg_s`` / ``v_cap_deg_s`` / ``a_cap_deg_s2``：点动与回放的默认速度/加速度；
    - ``anchor``：锚点参数（``role="anchor"`` 时有效）。
    """

    name: str
    vendor: Vendor
    motor_id: int
    mst_id: Optional[int] = None
    p_max: Optional[float] = None
    v_max: Optional[float] = None
    t_max: Optional[float] = None
    role: AxisRole = "joint"
    desc: str = ""
    dir: int = 1
    zero_deg: float = 0.0
    limit_deg: Optional[Tuple[float, float]] = None
    jog_deg_s: Optional[float] = None
    v_cap_deg_s: Optional[float] = None
    a_cap_deg_s2: Optional[float] = None
    anchor: Optional[AnchorConfig] = None

    def __post_init__(self) -> None:
        if self.vendor not in _VENDORS:
            raise ValueError(f"未知厂商 {self.vendor!r}（只支持 {_VENDORS}）")
        if self.role not in _ROLES:
            raise ValueError(f"未知轴角色 {self.role!r}（只支持 {_ROLES}）")
        self.name = str(self.name)
        self.motor_id = int(self.motor_id)
        if self.mst_id is not None:
            self.mst_id = int(self.mst_id)
        self.dir = 1 if int(self.dir) >= 0 else -1
        if self.anchor is not None and not isinstance(self.anchor, AnchorConfig):
            self.anchor = AnchorConfig.from_json(self.anchor)
        if self.anchor is None and self.role == "anchor":
            self.anchor = AnchorConfig()

    # ---- 身份 ----
    @property
    def is_damiao(self) -> bool:
        return self.vendor == "damiao"

    @property
    def is_xinxieji(self) -> bool:
        return self.vendor == "xinxieji"

    @property
    def is_anchor(self) -> bool:
        return self.role == "anchor"

    @property
    def is_joint(self) -> bool:
        return self.role == "joint"

    @property
    def label(self) -> str:
        """界面显示用：``J3 左肘``；没有描述时只显示名字。"""
        return f"{self.name} {self.desc}".strip()

    # ---- 逻辑角换算（raw 一律指"驱动原生单位的**度**表示"）----
    def to_logical(self, raw_deg: float) -> float:
        """原始角（°）→ 逻辑角（°）。"""
        return (float(raw_deg) - float(self.zero_deg)) * float(self.dir)

    def to_raw(self, logical_deg: float) -> float:
        """逻辑角（°）→ 原始角（°）。"""
        return float(logical_deg) * float(self.dir) + float(self.zero_deg)

    # ---- 限位 ----
    def clamp_logical(self, logical_deg: float) -> Tuple[float, bool]:
        """把逻辑角夹到软限位内，返回 ``(夹取后的角, 是否被夹过)``。"""
        if self.limit_deg is None:
            return float(logical_deg), False
        lo = float(min(self.limit_deg))
        hi = float(max(self.limit_deg))
        value = float(logical_deg)
        if value < lo:
            return lo, True
        if value > hi:
            return hi, True
        return value, False

    def within_limits(self, logical_deg: float, tol: float = 0.0) -> bool:
        """逻辑角是否在软限位内（``tol`` 给一点余量）。"""
        if self.limit_deg is None:
            return True
        lo = float(min(self.limit_deg)) - tol
        hi = float(max(self.limit_deg)) + tol
        return lo <= float(logical_deg) <= hi

    # ---- 速度/加速度默认值（未单独配置时用上层给的全局默认）----
    def jog_speed(self, default_deg_s: float) -> float:
        return float(self.jog_deg_s if self.jog_deg_s is not None else default_deg_s)

    def v_cap(self, default_deg_s: float) -> float:
        return float(self.v_cap_deg_s if self.v_cap_deg_s is not None else default_deg_s)

    def a_cap(self, default_deg_s2: float) -> float:
        return float(
            self.a_cap_deg_s2 if self.a_cap_deg_s2 is not None else default_deg_s2
        )

    # ---- 复制 ----
    def with_identity(self, motor_id: int, mst_id: Optional[int] = None) -> "AxisConfig":
        """复制一份并换掉电机 ID（ID 向导落盘前用，避免原地改坏运行中的轴）。"""
        return replace(
            self,
            motor_id=int(motor_id),
            mst_id=None if mst_id is None else int(mst_id),
        )

    def with_overrides(self, **kwargs: Any) -> "AxisConfig":
        """复制一份并覆盖任意字段（设置页保存用）。"""
        return replace(self, **kwargs)

    # ---- 序列化 ----
    def to_json(self) -> dict[str, object]:
        """转成 ``config.json`` 里的那一项（省略空字段，保持文件干净）。"""
        out: dict[str, object] = {
            "name": self.name,
            "vendor": self.vendor,
            "motor_id": self.motor_id,
        }
        if self.role != "joint":
            out["role"] = self.role
        if self.desc:
            out["desc"] = self.desc
        if self.mst_id is not None:
            out["mst_id"] = self.mst_id
        if self.p_max is not None:
            out["p_max"] = self.p_max
        if self.v_max is not None:
            out["v_max"] = self.v_max
        if self.t_max is not None:
            out["t_max"] = self.t_max
        if self.dir != 1:
            out["dir"] = self.dir
        if self.zero_deg:
            out["zero_deg"] = float(self.zero_deg)
        if self.limit_deg is not None:
            lo, hi = self.limit_deg
            out["limit_deg"] = [float(lo), float(hi)]
        if self.jog_deg_s is not None:
            out["jog_deg_s"] = float(self.jog_deg_s)
        if self.v_cap_deg_s is not None:
            out["v_cap_deg_s"] = float(self.v_cap_deg_s)
        if self.a_cap_deg_s2 is not None:
            out["a_cap_deg_s2"] = float(self.a_cap_deg_s2)
        if self.anchor is not None:
            out["anchor"] = self.anchor.to_json()
        return out

    @classmethod
    def from_json(cls, raw: object) -> "AxisConfig":
        """从 ``config.json`` 的一项构造；缺字段时报可读的中文错误。"""
        if not isinstance(raw, dict):
            raise ValueError(f"轴配置项须为对象，收到 {type(raw).__name__}")
        try:
            name = raw["name"]
            vendor = raw["vendor"]
            motor_id = raw["motor_id"]
        except KeyError as exc:
            raise ValueError(f"轴配置缺少必需字段 {exc.args[0]!r}") from exc
        limit = raw.get("limit_deg")
        limit_pair: Optional[Tuple[float, float]] = None
        if (
            isinstance(limit, Sequence)
            and not isinstance(limit, (str, bytes))
            and len(limit) == 2
        ):
            limit_pair = (float(limit[0]), float(limit[1]))
        return cls(
            name=str(name),
            vendor=str(vendor),  # type: ignore[arg-type]
            motor_id=int(motor_id),
            mst_id=None if raw.get("mst_id") is None else int(raw["mst_id"]),
            p_max=None if raw.get("p_max") is None else float(raw["p_max"]),
            v_max=None if raw.get("v_max") is None else float(raw["v_max"]),
            t_max=None if raw.get("t_max") is None else float(raw["t_max"]),
            role=str(raw.get("role", "joint")),  # type: ignore[arg-type]
            desc=str(raw.get("desc") or ""),
            dir=-1 if int(raw.get("dir", 1)) < 0 else 1,
            zero_deg=float(raw.get("zero_deg") or 0.0),
            limit_deg=limit_pair,
            jog_deg_s=_optional_float(raw.get("jog_deg_s")),
            v_cap_deg_s=_optional_float(raw.get("v_cap_deg_s")),
            a_cap_deg_s2=_optional_float(raw.get("a_cap_deg_s2")),
            anchor=(
                AnchorConfig.from_json(raw["anchor"])
                if raw.get("anchor") is not None
                else None
            ),
        )


@dataclass
class MotorState:
    """电机运行时状态（由各驱动解析反馈后填充，界面只读）。

    ``cmd_velocity`` / ``loop_active`` 用来区分「界面显示的速度」和
    「电机真的在按这个速度闭环」——测试台上这两者经常不一样。
    """

    temp: Optional[float] = None
    velocity: Optional[float] = None
    position: Optional[float] = None
    iq: Optional[float] = None
    torque: Optional[float] = None
    errors: list[str] = field(default_factory=list)
    online: bool = False
    mode: MotorMode = "unknown"
    cmd_velocity: Optional[float] = None
    loop_active: bool = False

    def copy(self) -> "MotorState":
        """浅拷贝（``errors`` 单独复制，避免调用方改到驱动内部那份）。"""
        clone = replace(self)
        clone.errors = list(self.errors)
        return clone

    def note_error(self, text: str) -> None:
        """追加一条错误文案（去重保序）。"""
        if text and text not in self.errors:
            self.errors.append(text)


__all__ = [
    "AnchorClampStyle",
    "AnchorConfig",
    "AnchorMode",
    "AxisConfig",
    "AxisRole",
    "MotorMode",
    "MotorState",
    "Vendor",
]
