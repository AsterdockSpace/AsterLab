"""Letting a Physical AI policy drive inside the local contact funnel.

Execution follows a two-stage layered architecture:
1. Global transit (L3 Planner): if the free end starts outside the target's
   capture funnel (for instance seated in its former anchor 1 m away), the
   deterministic collision-free planner brings it to the funnel entrance
   along the target axis.
2. Local precision contact (L2 Physical AI): inside the funnel, the policy
   receives the RGB-D end camera streams, 6D local contact wrench and RMA
   lag history, and outputs local pose steps ``ee_delta_local`` in the free
   end's outward docking frame. Supports both Stage-1 anchor docking
   (``anchor``) and Stage-2 connector socket insertion (``socket``).
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import wait
import sys
import time

import numpy as np

from .. import policy as _policy_mod
from ..exporting import RMA_STEPS, ee_lag_local, local_delta
from ..intent import EndPose, Refused, Stop, Transfer
from ..kinematics import pose_error
from ..objects import insert_settings
from ..observation import ACTION_HZ, apply_local_delta
from ..policy import HOLD_ABOVE, RETRACT_ABOVE, RETRACT_M, STAND_OFF_AFTER_S, check_actions, connect, packet
from .recovery import back_out
from .base import Dwell, Failed, Move, Settle, Skill, skill
from .walking import _dockable, _hands_free


@skill
class FollowPolicy(Skill):
    """Bring the free end into the target's funnel if outside it, then let a policy align and dock/insert with 6D compliance."""
    name = "follow_policy"
    title = "策略执行"
    needs = "已选定策略及锚点或插座目标；锚点须已标定且未失效，插座须已安装插拔工具"
    proves = "锚点目标已交接支撑，或插座目标已插入锁紧"
    params = {
        "policy": "策略：local:<名称>，或策略服务的地址 http://…",
        "anchor": "要对接的锚点编号（与 socket 二选一）",
        "socket": "要插入的连接器插座编号（与 anchor 二选一）",
        "instruction": "给策略的任务说明",
        "budget_s": "时间预算，仿真秒，默认 180",
        "refusals": "连续多少个动作被拒后停下，默认 10",
        "privileged": "观测包里是否带目标位姿；只给没有视觉的脚本替身用",
        "funnel": "位于捕获漏斗外时是否先由规划器送达漏斗入口，默认 True",
        "comply": "局部接触段是否启用六维接触力柔顺，默认 True",
    }
    contacts = ("anchor", "socket")

    FUNNEL_STANDOFF_M = .12
    #: While a reply is awaited and the simulation is ahead of the clock, how long to wait at a time before looking again, in real seconds.
    CATCH_UP_S = .02
    FUNNEL_MIN_ALONG_M = .075
    FUNNEL_MAX_ALONG_M = .18
    FUNNEL_MAX_ACROSS_M = .048
    FUNNEL_MAX_ANGLE_RAD = np.deg2rad(18)

    def __init__(self, **params):
        super().__init__(**params)
        self.report = {
            "queries": 0,
            "actions": 0,
            "chunk": 0,
            "refused": 0,
            "refusals": [],
            "latency_s": [],
            "thinking_s": 0.,
            "transfer_refused": 0,
            "takeover_s": 0.,
            "funnel_transited": False,
            "stopped": None,
        }
        self._policy = None
        self._policy_spec = None
        self._name = None
        self.intended = {"points": np.zeros((0, 3)), "clamp": False, "anchor": params.get("anchor")}

    def close(self):
        policy, self._policy, self._policy_spec = self._policy, None, None
        if policy is not None:
            policy.close()

    def _look_ahead(self, c, ahead):
        """Lay the coming local actions end to end in the support frame for the scene overlay."""
        pose = np.asarray(c.snapshot()["command_ee_support"], dtype=float)
        points = [pose[:3, 3].copy()]
        clamp = False
        for action in ahead:
            if action["clamp_wanted"].get(c.free_end):
                clamp = True
                break
            if action["ee_delta_local"] is not None:
                pose = apply_local_delta(pose, action["ee_delta_local"], c.free_end)
                points.append(pose[:3, 3].copy())
        self.intended = {"points": np.asarray(points), "clamp": clamp, "anchor": self.args.get("anchor")}

    @staticmethod
    def _caught_up(c, answered, pending):
        """The actions of a reply that are still to be done, where it was asked for before the actions in hand had run out.

        A reply starts from the moment it was asked for. While it was awaited, the robot went on with the chunk before for ``taken`` ticks; the reply's
        own actions for those ticks are left out, and the first of the rest is made to go, from where the command has got to, to where the reply would
        have had it by then. So a reply whose motion lies in its first actions, as a script's that goes to a goal, still gets there. Where nothing was
        done meanwhile, or the reply goes on from the one before, it is taken as it is.
        """
        if pending is None or not pending["taken"] or pending["end"] != c.free_end:
            return list(answered)
        taken, end = pending["taken"], pending["end"]
        planned = pending["command"]
        for index, action in enumerate(answered[:taken]):
            if action["clamp_wanted"].get(end):
                # Asked to lock before then: nothing of that is left out.
                return list(answered[index:])
            if action["ee_delta_local"] is not None:
                planned = apply_local_delta(planned, action["ee_delta_local"], end)
        rest = [dict(action) for action in answered[taken:]]
        now = np.asarray(c.snapshot()["command_ee_support"], dtype=float)
        if rest and rest[0]["ee_delta_local"] is not None:
            rest[0]["ee_delta_local"] = local_delta(now, apply_local_delta(planned, rest[0]["ee_delta_local"], end), end).tolist()
        elif not rest or rest[0]["clamp_wanted"].get(end):
            # The reply ends where it would have had the end by now: it is gone to first.
            rest.insert(0, {**{key: value for key, value in answered[taken - 1].items() if key not in ("ee_delta_local", "clamp_wanted")},
                            "ee_delta_local": local_delta(now, planned, end).tolist(), "clamp_wanted": {}})
        return rest

    @classmethod
    def within_funnel(cls, tcp, end, seat, axis, anchors, exclude_anchor=None):
        """Whether a pose of the free end is in the funnel over a seat: where a policy is handed the end, and from where the teacher docks it."""
        if any(a.id != exclude_anchor and pose_error(tcp, a.mate(end))[0] < .008 for a in anchors):
            # Seated in another anchor.
            return False
        apart = tcp[:3, 3] - seat[:3, 3]
        along = float(apart @ axis)
        across = float(np.linalg.norm(apart - along * axis))
        _, ang = pose_error(tcp, seat)
        return (cls.FUNNEL_MIN_ALONG_M <= along <= cls.FUNNEL_MAX_ALONG_M) and (across <= cls.FUNNEL_MAX_ACROSS_M) and (ang <= cls.FUNNEL_MAX_ANGLE_RAD)

    def _in_funnel(self, c, seat_or_station, axis=None, exclude_anchor=None):
        end = c.free_end
        if hasattr(seat_or_station, "mate"):
            exclude_anchor = seat_or_station.id
            axis = seat_or_station.pose[:3, 2]
            seat = seat_or_station.mate(end)
        else:
            seat = seat_or_station
        return self.within_funnel(c.free_pose(), end, seat, axis, c.scene.anchors, exclude_anchor)

    @property
    def source(self):
        return "policy:" + (self._name or "unknown")

    def ready(self, c):
        if "policy" not in self.args or ("anchor" in self.args) == ("socket" in self.args):
            raise Refused("策略执行需要指定策略，并给出锚点（anchor）或插座（socket）之一")
        _hands_free(c)
        if "anchor" in self.args:
            _dockable(c, self.args["anchor"])
            if self.args["anchor"] in c.bad_anchors:
                raise Refused(f"锚点 {self.args['anchor']} 已判为失效")
            if c.anchor_ids[c.support] == self.args["anchor"]:
                raise Refused("支撑端已位于该锚点")
        else:
            c.outlet(self.args["socket"])
            if c.tools[c.free_end] != "plug":
                raise Refused("插座策略执行需要活动端已安装插拔工具")
            if c.insertion_status(self.args["socket"])["latched"]:
                raise Refused("插头已在该插座内锁紧")
        budget = self.args.get("budget_s", 180.)
        most = self.args.get("refusals", 10)
        if not isinstance(budget, (int, float)) or isinstance(budget, bool) or not 0 < budget <= 3600 or not isinstance(most, int) or isinstance(most, bool) or not 1 <= most <= 100:
            raise Refused("时间预算须在 3600 秒以内，连续被拒的上限须为 1 到 100")
        spec = self.args["policy"]
        if self._policy is None or self._policy_spec != spec:
            self.close()
            self._policy = connect(spec)
            self._policy_spec = spec
        self._name = self._policy.name

    def run(self, c):
        kind = "socket" if "socket" in self.args else "anchor"
        c.seek(kind, self.args[kind])
        try:
            return (yield from self._follow(c))
        finally:
            c.seek()
            # Held at its own asking, the robot goes on saying so until the hold is left; otherwise what the policy last said ends with it.
            if c.phase != "HELD":
                c.stand_off(0., self.source)
            self.close()

    def _follow(self, c):
        policy = self._policy
        if policy is None:
            policy = connect(self.args["policy"])
            self._policy = policy
            self._policy_spec = self.args["policy"]
        self._name = policy.name
        is_socket = "socket" in self.args
        target_id = self.args["socket"] if is_socket else self.args["anchor"]
        report = self.report
        tick = 1 / ACTION_HZ - 1e-6
        poll_dt = c.CONTROL_STEPS * c.config["timestep_s"]
        if is_socket:
            task = {"id": "insert_into_socket", "instruction": self.args.get("instruction", "将活动端插头对准并插入指定插座"), "target_socket": target_id}
        else:
            task = {"id": "dock_to_anchor", "instruction": self.args.get("instruction", "把活动端对接到指定锚点"), "target_anchor": target_id}
        try:
            policy.reset(task)
        except (Refused, ValueError) as unusable:
            report["stopped"] = "policy"
            raise Failed("策略未给出可用动作：" + str(unusable)) from None

        deadline = c.time + float(self.args.get("budget_s", 180.))
        most = int(self.args.get("refusals", 10))
        use_comply = bool(self.args.get("comply", True))

        socket_lock = None
        if is_socket:
            outlet = c.outlet(target_id)
            limits = insert_settings(c.config)
            outward_axis = -np.asarray(outlet["pose"], dtype=float)[:3, 2]
            chosen_roll = 0
            seat, socket_lock = c.insertion_pose(target_id, float(outlet["depth_m"]) - .001, 0)
            if self.args.get("funnel", True) and not self._in_funnel(c, seat, outward_axis):
                reason = None
                for roll in (0, 90, 180, 270):
                    entry, socket_lock = c.insertion_pose(target_id, -limits["standoff_m"], roll)
                    seat, _ = c.insertion_pose(target_id, float(outlet["depth_m"]) - .001, roll)
                    try:
                        yield Move("funnel_approach", entry, {"socket": target_id, "lock": socket_lock, "onward": seat})
                        chosen_roll = roll
                        report["funnel_transited"] = True
                        break
                    except Failed as failure:
                        reason = str(failure)
                else:
                    raise Failed(f"插头无法到达插座漏斗入口：{reason}")
            task["roll_deg"] = chosen_roll
        else:
            station = c.scene.anchor(target_id)
            seat = station.mate(c.free_end)
            outward_axis = station.pose[:3, 2]
            if self.args.get("funnel", True) and not self._in_funnel(c, seat, outward_axis, exclude_anchor=target_id):
                scale = float(c.config.raw.get("geometry_scale", 1.))
                base_standoff = self.FUNNEL_STANDOFF_M * min(1., max(.7, scale))
                reason = None
                for factor in (1., .82):
                    entry = seat.copy()
                    entry[:3, 3] += (base_standoff * factor) * outward_axis
                    try:
                        yield Move("funnel_approach", entry, {"anchor_id": target_id, "onward": seat})
                        report["funnel_transited"] = True
                        break
                    except Failed as failure:
                        reason = str(failure)
                else:
                    raise Failed(f"活动端无法到达锚点漏斗入口：{reason}")

        ahead = []
        # The question put to the policy before the actions in hand ran out, so that the robot need not stand while it is answered: its reply, and how
        # many actions of the chunk before have been taken since it was put.
        pending = None
        row = 0
        history = deque(maxlen=RMA_STEPS)
        # Since when the policy has been asking, without a break, to stand off.
        asking = None
        # For a policy that looks at two instants in a row: the packet of the instant one action before the next question, and when it was made.
        before = None

        def show():
            """The packet for a question put now, with the instant one action before it if the policy looks at two and that instant was kept."""
            nonlocal before
            earlier = before[1] if before is not None and abs(c.time - before[0] - 1 / ACTION_HZ) < .5 / ACTION_HZ else None
            before = None
            return packet(c, task, privileged=bool(self.args.get("privileged")), history=history, depth=policy.depth, earlier=earlier)

        def done():
            return c.insertion_status(target_id)["latched"] if is_socket else (c.anchor_ids[c.support] == target_id)

        def refuse(reason):
            nonlocal row, ahead, pending
            row += 1
            report["refused"] += 1
            ahead, pending = [], None
            if len(report["refusals"]) < 20:
                report["refusals"].append(reason)
            if row >= most:
                report["stopped"] = "refused"
                c.submit(Stop(self.source, f"策略动作连续 {row} 次被拒"))
                raise Failed(f"策略动作连续 {row} 次被安全检查拒绝，已停止并交还人工：{reason}")

        while not done():
            if c.time >= deadline:
                report["stopped"] = "budget"
                raise Failed(f"策略在 {self.args.get('budget_s', 180.):.0f} 秒内未完成目标")
            if c.takeover:
                ahead, pending = [], None
                self._look_ahead(c, ahead)
                since = c.time
                yield Dwell(tick, "takeover")
                report["takeover_s"] += c.time - since
                continue
            if not ahead:
                if pending is None:
                    shown = show()
                    pending = {"future": policy.ask_async(shown), "asked": time.perf_counter(), "since": c.time, "taken": 0}
                future, asked, since = pending["future"], pending["asked"], pending["since"]
                waited = c.time
                while not future.done():
                    if c.time >= deadline:
                        report["stopped"] = "budget"
                        raise Failed(f"策略在 {self.args.get('budget_s', 180.):.0f} 秒内未完成目标")
                    if c.takeover:
                        break
                    # The robot waits for the reply for as long as the reply really takes. Run without a window the
                    # simulation goes many times faster than the clock, and stepping it on each turn here would spend
                    # seconds of the budget on a wait of a fraction of one; so it is stepped only once the clock has caught up.
                    ahead_s = (c.time - since) - (time.perf_counter() - asked)
                    if ahead_s > 0:
                        wait([future], timeout=min(ahead_s, self.CATCH_UP_S))
                        continue
                    yield Dwell(poll_dt, "policy_thinking")
                report["thinking_s"] += c.time - waited
                if c.takeover:
                    pending = None
                    continue
                try:
                    answered = check_actions(future.result())
                except (Refused, ValueError) as unusable:
                    report["stopped"] = "policy"
                    raise Failed("策略未给出可用动作：" + str(unusable)) from None
                wall_s = time.perf_counter() - asked
                report["queries"] += 1
                report["latency_s"].append(wall_s)
                if policy.remote:
                    wire_s = float(getattr(policy, "last_wire_s", wall_s))
                    report.setdefault("wire_latency_s", []).append(wire_s)
                    if wall_s >= _policy_mod.SLOW_REQUEST_S and (wall_s - wire_s) >= _policy_mod.SLOW_REQUEST_S * .5:
                        sess = str(getattr(policy, "session", "-"))[:8]
                        print(
                            f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] SLOW_POLL /act "
                            f"session={sess} wall={wall_s * 1000.:.1f}ms wire={wire_s * 1000.:.1f}ms "
                            f"main_stall={(wall_s - wire_s) * 1000.:.1f}ms",
                            file=sys.stderr,
                            flush=True,
                        )
                report["chunk"] = len(answered)
                ahead, pending = self._caught_up(c, answered, pending if getattr(policy, "from_asking", True) else None), None
                if not ahead:
                    continue

            self._look_ahead(c, ahead)
            if getattr(policy, "earlier", False) and len(ahead) == 2 and pending is None:
                # The next question is put one action from now; what it looks like here goes along with it.
                before = (c.time, packet(c, task, history=history, depth=policy.depth))
            if len(ahead) == 1 and report["chunk"] > 1 and pending is None and not ahead[0]["clamp_wanted"].get(c.free_end):
                # The last of a chunk: the next is asked for now, from things as they are, and is being worked out while this one is done.
                shown = show()
                pending = {"future": policy.ask_async(shown), "asked": time.perf_counter(), "since": c.time, "taken": 0,
                           "command": np.asarray(c.snapshot()["command_ee_support"], dtype=float), "end": c.free_end}
            action = ahead.pop(0)
            if pending is not None:
                pending["taken"] += 1
            report["actions"] += 1
            snap = c.snapshot()
            history.append(ee_lag_local(snap))

            # What the policy makes of standing off is said to the controller with every action, so that what is recorded says it sample by sample.
            level = 1. if action["retract_or_hold"] >= RETRACT_ABOVE else .5 if action["retract_or_hold"] >= HOLD_ABOVE else 0.
            c.stand_off(level, self.source)
            asking = (c.time if asking is None else asking) if level else None
            if level and c.time - asking >= STAND_OFF_AFTER_S - 1e-6:
                # It has gone on asking long enough to be taken at its word. It backs straight out of the mouth first if that is what it asks, by
                # steps that are checked like any other of its actions, then stops and holds, and the attempt is handed back.
                backed = 0.
                if level == 1.:
                    backed = yield from back_out(c, self.source, RETRACT_M, lock=socket_lock, yielding=False)
                report["stopped"] = "retract" if backed else "hold"
                c.submit(Stop(self.source, "策略请求驻留"))
                raise Failed(f"策略判断无法继续，已{f'沿对接轴退回 {backed * 1000:.0f} mm 并' if backed else ''}停止保持，等待人工处置")

            if action["clamp_wanted"].get(c.free_end):
                yield Settle("settling")
                if is_socket:
                    if c.insertion_status(target_id)["latched"]:
                        break
                    refuse("插头尚未插到位并触发锁紧信号")
                else:
                    verdict = c.submit(Transfer(self.source, target_id))
                    if verdict:
                        row = 0
                        yield Settle("transfer")
                        continue
                    report["transfer_refused"] += 1
                    refuse(verdict.reason)
            elif action["ee_delta_local"] is not None and c.phase in ("IDLE", "JOGGING"):
                cmd_support = apply_local_delta(snap["command_ee_support"], action["ee_delta_local"], c.free_end)
                scale = float(action.get("comply_scale", 1.))
                has_wrench = snap["ee_wrench_local"][c.free_end] is not None
                base_stiff = 220. if is_socket else c.JOG_GUARD["comply_n_s_per_m"]
                guard = (
                    {
                        "comply_n_s_per_m": base_stiff / scale,
                        "comply_rot_nm_s_per_rad": c.JOG_GUARD["comply_rot_nm_s_per_rad"] / scale,
                    }
                    if use_comply and has_wrench
                    else None
                )
                verdict = c.submit(EndPose(self.source, c.anchor @ cmd_support, within_s=1 / ACTION_HZ, guard=guard, lock=socket_lock))
                if not verdict and not is_socket and action["ee_delta_local"][2] > 0:
                    base_step = np.asarray(action["ee_delta_local"], dtype=float)
                    lat_step = float(np.linalg.norm(base_step[:2]))
                    rot_step = float(np.linalg.norm(base_step[3:]))
                    if (1e-4 <= lat_step <= .010 or np.deg2rad(.15) <= rot_step <= np.deg2rad(6.)) and lat_step <= .010:
                        for z_backoff in (0., -.003):
                            tangential = base_step.copy()
                            tangential[2] = z_backoff
                            tan_support = apply_local_delta(snap["command_ee_support"], tangential, c.free_end)
                            verdict = c.submit(EndPose(self.source, c.anchor @ tan_support, within_s=1 / ACTION_HZ, guard=guard, lock=socket_lock))
                            if verdict:
                                ahead, pending = [], None
                                break
                if verdict:
                    row = 0
                else:
                    refuse(verdict.reason or c.message)
            yield Dwell(tick, "policy")
        if is_socket:
            yield Settle("seating")

    def achieved(self, c):
        if "socket" in self.args:
            if not c.insertion_status(self.args["socket"])["latched"]:
                raise Failed("策略未将插头插入插座并锁紧")
        elif c.anchor_ids[c.support] != self.args["anchor"]:
            raise Failed("策略未将支撑交接至指定锚点")
