"""The demonstration a scene comes with, and the way to an anchor.

Both are skills carried out by the skill runner. ``RouteRunner`` picks the
skill from how it is asked and reports the progress a route is followed by.
"""
from __future__ import annotations

from .skills import Demonstrate,RestoreHost,Runner,TakeBoard,navigation_route


class RouteRunner(Runner):
    RESTORED_RAD=RestoreHost.RESTORED_RAD
    RESTORE_LOOPS=RestoreHost.RESTORE_LOOPS

    def __init__(self,controller,loop=None,route=None,*,grasp_only=False,restore=False):
        loop=controller.scene.loop if loop is None else bool(loop)
        self.route_override=list(route) if route is not None else None
        self.grasp_only=grasp_only
        # Turn a free-floating host back to its initial attitude instead of walking a route.
        self.restore=restore
        super().__init__(controller,RestoreHost() if restore else TakeBoard() if grasp_only else Demonstrate(route=self.route_override,loop=loop))
        self._loop=loop

    @property
    def loop(self):
        return self._loop

    @loop.setter
    def loop(self,value):
        self._loop=bool(value)
        if isinstance(self.skill,Demonstrate):self.skill.loop=self._loop

    @property
    def route(self):
        return self.skill.route(self.controller) if isinstance(self.skill,Demonstrate) else []

    @property
    def index(self):
        return getattr(self.skill,"index",0)

    @property
    def cycles(self):
        return getattr(self.skill,"cycles",0)

    @property
    def loops(self):
        return getattr(self.skill,"loops",0)

    def status(self):
        stage="待下一步" if self.waiting else self.stage
        if self.restore and (self.active or self.loops):return f"回正基座 · 已完成 {self.loops} 个回环 · {stage}"
        if self.active or self.cycles:return f"路线 {min(self.index+1,len(self.route))}/{len(self.route)} · 完成 {self.cycles} 轮 · {stage}"
        return "路线待启动"
