"""A gate in a task: the robot stops there, at rest, and goes on only when it is approved.

Where the people who answer for the robot are a link away, what they decide is
not each motion but whether a stretch of a task may begin: before the first
release of a support in orbit, before entering space nobody has looked at. A
task says where by a step of this skill, and the runner waits there.
"""
from __future__ import annotations

from .base import Gate,Skill,skill


@skill
class AwaitApproval(Skill):
    name="gate";title="等待批准"
    needs="无";proves="该栅格已获批准"
    params={"name":"栅格名称，批准时按它指明","summary":"请批准方核对的内容"}

    def run(self,c):
        yield Gate(str(self.args.get("name","gate")),str(self.args.get("summary","")))

    def describe(self):
        return f"等待批准 {self.args.get('name','gate')}"
