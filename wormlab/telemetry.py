"""The robot's state as it comes down a narrow link: one frame of 160 bytes.

No video comes down from orbit in real time. What does is enough of the state
to redraw the robot on the ground, where its shape and the spacecraft's are
already known: at 1 Hz a frame is 1.28 kbit/s, at 5 Hz in contact 6.4 kbit/s.

A frame (``wormlab.telemetry/1``) holds a selection of an observation
(``wormlab.observation/2``), each number as an integer of a fixed step, in the
order of ``LAYOUT``, little-endian, closed by a CRC-32 of all that precedes it.
A number that is not known goes down as the lowest value its integer can hold
and comes back as None. Names go down as their place in lists both ends hold:
the anchors, tools, wings and sockets of the scene, given as ``names``.

NumPy and the standard library only: the ground reads frames without the simulation.
"""
from __future__ import annotations

import struct
import zlib

import numpy as np

from .so3 import quaternion_rotation, rotvec

SCHEMA = "wormlab.telemetry/1"
SIZE = 160
MAGIC, VERSION = b"WT", 1
PHASES = ("IDLE", "MOVING", "TRANSFER", "JOGGING", "HELD")
STAGES = (None, "clamping", "confirming", "releasing")
LOCKS = ("released", "clamping", "clamped", "releasing", "failed", "stopped")
#: What the ten temperatures are of.
WARM = ("J1", "J2", "J3", "J4", "J5", "J6", "J7", "L0", "L8", "controller")
DEG = np.pi / 180.

# name, struct code, how many, step (value = integer * step), and what it is, as the specification lists it.
LAYOUT = (
    ("magic", "2s", 1, None, "帧头，固定为 WT"),
    ("version", "B", 1, None, "版本号"),
    ("sequence", "B", 1, None, "帧序号，满 256 回零"),
    ("time", "Q", 1, 1e-6, "控制器时间戳，s"),
    ("support", "B", 1, None, "支撑端，0 为 A，1 为 B"),
    ("phase", "B", 1, None, "控制器阶段的序号"),
    ("transfer_stage", "B", 1, None, "换支撑步骤的序号，0 为不在换支撑"),
    ("anchor", "B", 2, None, "A、B 两端所在锚点的序号"),
    ("flags", "B", 1, None, "状态位"),
    ("lock_state", "B", 2, None, "L0、L8 锁紧轴状态的序号"),
    ("lock_flags", "B", 2, None, "L0、L8 锁紧轴的指令与压紧位"),
    ("lock_travel", "h", 2, .01 * DEG, "L0、L8 自松开位起的行程，rad"),
    ("lock_torque", "h", 2, .001, "L0、L8 扭矩，N·m"),
    ("q", "h", 7, 1.05e-4, "J1–J7 实测角度，rad"),
    ("qd", "h", 7, 1e-4, "J1–J7 实测角速度，rad/s"),
    ("torque", "h", 7, .01, "J1–J7 驱动力矩，N·m"),
    ("force", "h", 3, .01, "活动端接触力 fx、fy、fz，末端对接系，N"),
    ("moment", "h", 3, .001, "活动端接触力矩 tx、ty、tz，末端对接系，N·m"),
    ("clearance", "h", 1, 1e-4, "运动中的最小间隙，m"),
    ("refused", "H", 1, None, "策略动作连续被拒的次数"),
    ("host_turn", "h", 3, .005 * DEG, "基座姿态，旋转向量，rad"),
    ("host_rate", "h", 3, 1e-5, "基座角速度，rad/s"),
    ("tag_seen", "B", 1, None, "是否读到二维码"),
    ("tag_confidence", "B", 1, 1 / 255, "二维码重投影置信度"),
    ("tag_position", "h", 3, 1e-4, "二维码位置，末端对接系，m"),
    ("tag_turn", "h", 3, .01 * DEG, "二维码姿态，旋转向量，rad"),
    ("policy_spread", "h", 1, 1e-5, "策略最近一次回答的离散度，m"),
    ("policy_chunk", "B", 1, None, "策略最近一次回答的动作数"),
    ("policy_latency", "B", 1, .01, "策略最近一次回答的耗时，s"),
    ("tool", "B", 2, None, "A、B 两端所装作业部的序号"),
    ("jaw", "B", 2, 1e-3, "A、B 两端抓手的指间距，m"),
    ("wing", "h", 2, .01 * DEG, "前两个太阳翼的展开角，rad"),
    ("socket", "h", 2, 1e-4, "前两个插座的插入深度，m"),
    ("anchors_failed", "H", 1, None, "失效锚点的位图"),
    ("bus_voltage", "h", 1, .01, "母线电压，V"),
    ("bus_current", "h", 1, .01, "母线电流，A"),
    ("temperature", "h", 10, .1, "十处温度，°C"),
)
BODY = struct.Struct("<" + "".join(f"{count}{code}" if code != "2s" else code for _, code, count, _, _ in LAYOUT))
assert BODY.size + 4 == SIZE
UNKNOWN = {"h": -32768, "B": 255, "H": 65535}
MOST = {"h": 32767, "B": 254, "H": 65534, "Q": 2 ** 64 - 1}


#: The largest joint angle a frame holds as it is, rad.
Q_MOST = MOST["h"] * next(step for name, _, _, step, _ in LAYOUT if name == "q")


def names(scene):
    """The lists a frame's names are places in, taken from a scene: both ends of the link hold the same scene and the same tools."""
    from .tooling import catalogue
    return {"anchors": [anchor.id for anchor in scene.anchors], "tools": list(catalogue()["tools"]),
            "wings": [wing["id"] for wing in scene.wings], "sockets": [socket["id"] for socket in scene.sockets]}


def describe(names=None):
    """A frame's layout as data, for whoever reads frames without this module: where each number is, its type and step, and the lists that states and names are places in."""
    fields, at = [], 0
    for name, code, count, step, about in LAYOUT:
        size = struct.calcsize("<" + (code if code == "2s" else f"{count}{code}"))
        fields.append({"name": name, "type": code, "count": count, "step": step, "offset": at, "bytes": size, "about": about})
        at += size
    return {"schema": SCHEMA, "size": SIZE, "byte_order": "little", "magic": MAGIC.decode("ascii"), "version": VERSION, "fields": fields, "crc32": {"offset": at, "bytes": 4},
            "unknown": dict(UNKNOWN), "phases": list(PHASES), "stages": list(STAGES), "locks": list(LOCKS), "temperatures": list(WARM), "names": names}


def _place(name, among):
    return UNKNOWN["B"] if name is None or name not in among else among.index(name)


def _bits(*on):
    return sum(1 << place for place, value in enumerate(on) if value)


def pack(row, names, sequence=0, *, clearance_m=None, refused=0, policy=None, health=None):
    """One frame from an observation.

    What an observation does not hold is given beside it: the least clearance
    of the motion under way, how many actions of the policy were refused in a
    row, what the policy last answered (``spread_m``, ``chunk``, ``latency_s``)
    and the health of the hardware (``bus_v``, ``bus_a``, ``temperature_c`` in
    the order of ``WARM``). Anything left out goes down as not known.
    """
    end, locks, policy, health = row["free_end"], row["clamp"], policy or {}, health or {}
    wrench = (row.get("ee_wrench_local") or {}).get(end)
    tag = row.get("fiducial_local")
    host = row.get("host") or {}
    wings, sockets, jaws = row.get("wings") or {}, row.get("sockets") or {}, row.get("jaw") or {}
    warm = health.get("temperature_c") or [None] * len(WARM)
    values = {
        "magic": [MAGIC], "version": [VERSION], "sequence": [int(sequence) % 256], "time": [row["sim_time_s"]],
        "support": ["AB".index(row["support"])], "phase": [PHASES.index(row["phase"])], "transfer_stage": [STAGES.index(row.get("transfer_stage"))],
        "anchor": [_place(row["anchor_ids"][e], names["anchors"]) for e in "AB"],
        "flags": [_bits(row["attached"]["A"], row["attached"]["B"], row.get("takeover"), row.get("stale"))],
        "lock_state": [LOCKS.index(locks[e]["state"]) for e in "AB"],
        "lock_flags": [_bits(locks[e]["wanted"], locks[e]["engaged"]) for e in "AB"],
        "lock_travel": [locks[e]["travel_rad"] for e in "AB"], "lock_torque": [locks[e]["torque_nm"] for e in "AB"],
        # A joint that turns without end can stand whole turns from zero, further than the field reaches: it goes down as the same posture within one turn.
        "q": [value if abs(value) <= Q_MOST else (value + np.pi) % (2 * np.pi) - np.pi for value in row["q_rad"]], "qd": row["qd_rad_s"], "torque": row["actuator_torque_nm"],
        "force": [None] * 3 if wrench is None else wrench[:3], "moment": [None] * 3 if wrench is None else wrench[3:],
        "clearance": [clearance_m], "refused": [int(refused)],
        "host_turn": rotvec(quaternion_rotation(host["quaternion_wxyz"])) if host else [None] * 3,
        "host_rate": host.get("angular_velocity_rad_s", [None] * 3),
        "tag_seen": [UNKNOWN["B"] if tag is None else int(tag[6] > .5)], "tag_confidence": [None if tag is None else tag[7]],
        "tag_position": [None] * 3 if tag is None else tag[:3], "tag_turn": [None] * 3 if tag is None else tag[3:6],
        "policy_spread": [policy.get("spread_m")], "policy_chunk": [policy.get("chunk", UNKNOWN["B"])], "policy_latency": [policy.get("latency_s")],
        "tool": [_place((row.get("tools") or {}).get(e), names["tools"]) for e in "AB"],
        "jaw": [None if jaws.get(e) is None else jaws[e]["opening_m"] for e in "AB"],
        "wing": [wings[name]["angle_rad"] if name in wings else None for name in (names["wings"] + [None, None])[:2]],
        "socket": [sockets[name]["depth_m"] if name in sockets else None for name in (names["sockets"] + [None, None])[:2]],
        "anchors_failed": [_bits(*(name in (row.get("anchors_failed") or ()) for name in names["anchors"][:16]))],
        "bus_voltage": [health.get("bus_v")], "bus_current": [health.get("bus_a")], "temperature": list(warm),
    }
    raw = []
    for name, code, count, step, _ in LAYOUT:
        given = list(values[name])
        if len(given) != count:
            raise ValueError(f"{name} 须为 {count} 个数")
        for value in given:
            if step is None:
                raw.append(value)
            elif value is None or not np.isfinite(value):
                raw.append(UNKNOWN[code])
            else:
                low = 0 if code in "BHQ" else -MOST[code]
                raw.append(int(np.clip(round(float(value) / step), low, MOST[code])))
    body = BODY.pack(*raw)
    return body + struct.pack("<I", zlib.crc32(body))


def unpack(frame, names):
    """An observation's worth of a frame, in the observation's own names and units. Raises ValueError for anything that is not a whole, undamaged frame of this version."""
    if len(frame) != SIZE:
        raise ValueError(f"遥测帧须为 {SIZE} 字节")
    body, (check,) = frame[:-4], struct.unpack("<I", frame[-4:])
    if zlib.crc32(body) != check:
        raise ValueError("遥测帧校验不符")
    raw, got = iter(BODY.unpack(body)), {}
    for name, code, count, step, _ in LAYOUT:
        read = [next(raw) for _ in range(count)]
        if step is not None:
            read = [None if value == UNKNOWN.get(code) else value * step for value in read]
        got[name] = read
    if got["magic"][0] != MAGIC or got["version"][0] != VERSION:
        raise ValueError("不是 " + SCHEMA)

    def named(place, among):
        return among[place] if place < len(among) else None

    def whole(values):
        return None if any(value is None for value in values) else list(values)

    support = "AB"[got["support"][0]]
    flags, force, moment = got["flags"][0], whole(got["force"]), whole(got["moment"])
    tag = None if got["tag_seen"][0] == UNKNOWN["B"] else got["tag_position"] + got["tag_turn"] + [float(got["tag_seen"][0]), got["tag_confidence"][0]]
    return {
        "schema": SCHEMA, "sequence": got["sequence"][0], "sim_time_s": got["time"][0],
        "support": support, "free_end": "B" if support == "A" else "A", "phase": PHASES[got["phase"][0]], "transfer_stage": STAGES[got["transfer_stage"][0]],
        "anchor_ids": {end: named(got["anchor"][i], names["anchors"]) for i, end in enumerate("AB")},
        "attached": {"A": bool(flags & 1), "B": bool(flags & 2)}, "takeover": bool(flags & 4), "stale": bool(flags & 8),
        "clamp": {end: {"state": LOCKS[got["lock_state"][i]], "wanted": bool(got["lock_flags"][i] & 1), "engaged": bool(got["lock_flags"][i] & 2),
                        "travel_rad": got["lock_travel"][i], "torque_nm": got["lock_torque"][i]} for i, end in enumerate("AB")},
        "q_rad": got["q"], "qd_rad_s": got["qd"], "actuator_torque_nm": got["torque"],
        "ee_wrench_local": None if force is None or moment is None else force + moment,
        "clearance_m": got["clearance"][0], "refused": got["refused"][0],
        "host": {"rotation_vector_rad": whole(got["host_turn"]), "angular_velocity_rad_s": whole(got["host_rate"])},
        "fiducial_local": tag,
        "policy": {"spread_m": got["policy_spread"][0], "chunk": None if got["policy_chunk"][0] == UNKNOWN["B"] else got["policy_chunk"][0], "latency_s": got["policy_latency"][0]},
        "tools": {end: named(got["tool"][i], names["tools"]) for i, end in enumerate("AB")},
        "jaw_opening_m": dict(zip("AB", got["jaw"])),
        "wings_angle_rad": dict(zip(names["wings"], got["wing"])), "sockets_depth_m": dict(zip(names["sockets"], got["socket"])),
        "anchors_failed": [name for place, name in enumerate(names["anchors"][:16]) if got["anchors_failed"][0] >> place & 1],
        "health": {"bus_v": got["bus_voltage"][0], "bus_a": got["bus_current"][0], "temperature_c": got["temperature"]},
    }
