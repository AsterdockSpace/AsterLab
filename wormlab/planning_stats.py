"""Per-request computation telemetry, isolated between planning threads."""
from contextvars import ContextVar
from functools import wraps
import time

CURRENT=ContextVar('wormlab_planning_statistics',default=None)
COUNTERS=('ik_calls','optimizer_attempts','solver_nfev','solver_njev','residual_evaluations','fk_calls','collision_checks','edge_checks','rrt_iterations','rrt_extensions','rrt_nodes','collision_checker_builds')

class PlanningStats:
    def __init__(self,progress=None):
        self.values={k:0 for k in COUNTERS};self.started=time.perf_counter();self.progress=progress;self.last_publish=0

    def snapshot(self):return {**self.values,'elapsed_s':time.perf_counter()-self.started}

    def publish(self,force=False):
        now=time.perf_counter()
        if self.progress is not None and (force or now-self.last_publish>=.25):
            self.last_publish=now;self.progress(self.snapshot())

def count(name,amount=1):
    stats=CURRENT.get()
    if stats is not None:
        stats.values[name]=stats.values.get(name,0)+amount;stats.publish()

def measured(counter,seconds=None):
    def decorate(fn):
        @wraps(fn)
        def call(*args,**kwargs):
            stats=CURRENT.get()
            if stats is None:return fn(*args,**kwargs)
            count(counter);started=time.perf_counter()
            try:return fn(*args,**kwargs)
            finally:
                if seconds:stats.values[seconds]=stats.values.get(seconds,0.)+time.perf_counter()-started
        return call
    return decorate
