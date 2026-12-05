"""Skills: the things the robot can be asked to do, and the runner that carries them out."""
from .base import Call,Dwell,Failed,Gate,Move,Ready,Record,SKILLS,SKIPPED,Settle,Skill,Wait,catalogue,make,skill
from .runner import Runner
from .walking import Dock,RestoreHost,Walk,navigation_route
from .board import Demonstrate,ShowBoard,TakeBoard
from .observing import Observe
from .reaching import Reach
from .workpart import AimTool,StowTool,TakeTool
from .grasping import GraspObject,PlaceObject
from .inserting import Extract,Insert
from .wings import AssistWing,DeployWing
from .policy import FollowPolicy
from .perceiving import RefineTarget
from .gates import AwaitApproval
from .recovery import ApplyRefinement,Retract
