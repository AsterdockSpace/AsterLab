"""The display board, and the demonstration a scene comes with."""
from __future__ import annotations

import numpy as np

from ..intent import Grasp,PutDown,Refused
from .base import Call,Dwell,Failed,Move,Skill,skill
from .walking import _dockable,Walk,_hands_free


@skill
class TakeBoard(Skill):
    """Dock the free end to the back of the display board and take hold of it."""
    name="take_board";title="取展示牌"
    needs="场景含展示牌，且尚未握持";proves="活动端已握持展示牌"
    contacts=("prop",)

    def ready(self,c):
        if not c.scene.prop:raise Refused("场景没有展示牌")
        _hands_free(c)

    def run(self,c):
        yield Move("grasp",c.scene.prop_grasp_pose(c.free_end))
        c.submit(Grasp(self.source)).require()

    def achieved(self,c):
        if not c.prop_held:raise Failed("展示牌未握持成功")


@skill
class ShowBoard(Skill):
    """Pick the display board up, raise and turn it for the camera, put it back where it stood and withdraw."""
    name="show_board";title="展示展示牌"
    needs="场景含展示牌，且尚未握持";proves="展示牌已举起展示并放回原位"
    contacts=("prop",)
    #: How long the raised board is held up, s.
    DISPLAY_S=1.5

    def ready(self,c):
        TakeBoard().ready(c)

    def run(self,c):
        yield Call(TakeBoard())
        prop=c.scene.prop;poses=prop.get("presentation_board_poses")
        if not poses:
            pose=np.asarray(prop["board_pose"],dtype=float).copy();pose[:3,3]+=prop["lift_delta_m"]
            poses=[pose]
        for pose in poses:yield Move("lift",c.prop_motion_target(pose))
        c.message="已举起并翻转展示牌，随后放回地面"
        c.event("prop_raised",end=c.prop_held,board_pose=c.prop_pose().tolist())
        yield Dwell(self.DISPLAY_S,"display")
        for pose in list(reversed(poses[:-1]))+[prop["board_pose"]]:yield Move("lower",c.prop_motion_target(pose))
        c.submit(PutDown(self.source)).require()
        target=c.scene.prop_grasp_pose(c.free_end);target[:3,3]+=np.array([0,0,.15])
        yield Move("retreat",target)

    def achieved(self,c):
        if c.prop_held:raise Failed("展示牌未放回")


@skill
class Demonstrate(Skill):
    """A scene's demonstration: walk its route, show its board if it has one and walk back, once or round and round."""
    name="demonstrate";title="场景演示"
    needs="场景已设定路线，途经锚点均已标定；未握持展示牌";proves="路线执行完毕；场景含展示牌时已展示并放回"
    params={"route":"代替场景路线的锚点编号；给出时不展示展示牌","loop":"是否循环"}
    contacts=("anchor","prop")

    def __init__(self,**params):
        super().__init__(**params)
        self.loop=bool(self.args.get("loop",False));self.cycles=0;self.returning=False;self.walk=None

    @property
    def index(self):
        """How many anchors of the route in hand have been reached."""
        return self.walk.index if self.walk else 0

    def route(self,c):
        """The route in hand: the one given, the way back from the board, or the scene's."""
        if "route" in self.args:return self.args["route"]
        return c.scene.prop.get("return_route",[]) if self.returning else c.scene.route

    def ready(self,c):
        if not self.route(c):raise Refused("场景路线为空，请先设置锚点路线")
        for anchor_id in self.route(c):_dockable(c,anchor_id)
        _hands_free(c)

    def run(self,c):
        self.cycles=0;board="route" not in self.args and c.scene.prop is not None
        while True:
            self.returning=False;self.walk=Walk(route=self.route(c))
            if not (yield Call(self.walk)):return
            if board:
                yield Call(ShowBoard())
                self.returning=True;back=self.route(c);self.walk=Walk(route=back)
                if back and not (yield Call(self.walk)):return
            self.cycles+=1
            c.event("route_cycle_completed",scene_id=c.scene.id,cycle=self.cycles)
            if not self.loop:
                c.message="任务完成，保持当前锚点";return
