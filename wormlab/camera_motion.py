"""Time-based camera springs with explicit speed and acceleration bounds."""
import numpy as np

def advance(value,velocity,target,dt,*,speed,acceleration,settle_time):
    value=np.asarray(value,dtype=float).copy();velocity=np.asarray(velocity,dtype=float).copy()
    target=np.asarray(target,dtype=float);remaining=float(np.clip(dt,0,.12))
    omega=2/settle_time
    while remaining>1e-10:
        step=min(remaining,.01);remaining-=step
        force=omega**2*(target-value)-2*omega*velocity
        magnitude=float(np.linalg.norm(force))
        if magnitude>acceleration:force*=acceleration/magnitude
        velocity+=force*step
        magnitude=float(np.linalg.norm(velocity))
        if magnitude>speed:velocity*=speed/magnitude
        value+=velocity*step
    return value,velocity
