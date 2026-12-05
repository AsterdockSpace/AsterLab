"""What is known of the space round a bench.

A drawing says where things ought to stand and leaves out what nobody drew.
On the way round a bench by hand two things are learned about the space
itself. Where the robot's own body has been was empty, or it could not have
been there. And what the range sensor in the free end looked through, before
its reading ended on something, was empty too; where a reading ended on a
thing the scene does not have, something stands.

The rest has not been looked at, and space that has not been looked at is
taken to be in the way: it goes into the calibrated scene as obstacles, for
a person to take out one by one once they have looked.

Space is kept as a grid of cells and is known only as finely as the grid. A
cell the body passed through, or enough readings passed through, counts as
empty whole, though only part of it was seen; a thing smaller than a cell
that no reading ended on can be missed.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from . import tooling

#: The grain of the grid; how far from the line through its joints the robot's body reaches; how much room is left round the body
#: where it has been, so that the way it went stays open when the clearance is doubled; how many readings must pass through a cell
#: for it to count as looked through; how far short of where a reading ended the looking-through stops; how near to something the
#: scene has a reading must end to be that thing; how far beyond the length of the arm the grid reaches.
DEFAULTS={"cell_m":.04,"body_m":.045,"room_m":.01,"passes":3,"short_m":.03,"known_m":.03,"beyond_m":.1}
#: The seat and the legs of an anchor, as a cylinder about its axis: its radius, and how far below and above the seat it reaches.
ANCHOR_M=(.05,.125,.02)


def settings(config):
    """How space is kept. Placeholders until a range sensor is chosen."""
    return {**DEFAULTS,**{key:value for key,value in config.raw.get("space",{}).items() if key in DEFAULTS}}


class Space:
    """A grid of cells over a box of the scene frame: which the body has been in, how many readings passed through each, and in which a reading ended on something not in the scene."""

    def __init__(self,low,high,cell_m,passes=DEFAULTS["passes"]):
        self.cell=float(cell_m);self.low=np.asarray(low,dtype=float).copy();self.needed=int(passes)
        self.shape=tuple(int(n) for n in np.maximum(1,np.ceil((np.asarray(high,dtype=float)-self.low)/self.cell-1e-9)))
        self.swept=np.zeros(self.shape,dtype=bool);self.passes=np.zeros(self.shape,dtype=np.uint16);self.struck=np.zeros(self.shape,dtype=bool)

    def _cells(self,points):
        """The cell each point falls in, and whether it falls in the grid at all."""
        index=np.floor((np.asarray(points,dtype=float)-self.low)/self.cell).astype(int)
        return index,((index>=0)&(index<self.shape)).all(axis=1)

    def centres(self):
        """The centre of every cell, as an array the shape of the grid by three."""
        axes=[self.low[i]+(np.arange(self.shape[i])+.5)*self.cell for i in range(3)]
        return np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1)

    def sweep(self,chain,reach_m):
        """The body is here: the line through these points, and whatever is within reach of it. No part of a cell left out is nearer the line than the reach less half the cell's diagonal."""
        chain=np.asarray(chain,dtype=float);steps=[np.linspace(a,b,max(2,int(np.ceil(np.linalg.norm(b-a)/(self.cell/2)))+1)) for a,b in zip(chain[:-1],chain[1:])]
        points=np.concatenate(steps);span=int(np.ceil(reach_m/self.cell))+1
        index,_=self._cells(points);low=np.maximum(index.min(axis=0)-span,0);high=np.minimum(index.max(axis=0)+span+1,self.shape)
        if (high<=low).any():return
        axes=[self.low[i]+(np.arange(low[i],high[i])+.5)*self.cell for i in range(3)]
        centres=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)
        # Distance from each cell centre to the nearest piece of the line.
        nearest=np.full(len(centres),np.inf)
        for a,b in zip(chain[:-1],chain[1:]):
            along=b-a;length=float(along @ along)
            t=np.clip((centres-a) @ along/length,0,1) if length>1e-12 else np.zeros(len(centres))
            nearest=np.minimum(nearest,np.linalg.norm(centres-(a+t[:,None]*along),axis=1))
        block=self.swept[low[0]:high[0],low[1]:high[1],low[2]:high[2]]
        block|=(nearest<=reach_m).reshape(block.shape)

    def look(self,origin,ends,short_m):
        """Readings taken from a point, each ending where its row of ``ends`` says: what lies between, up to a little short of the end, was looked through."""
        origin=np.asarray(origin,dtype=float);ends=np.asarray(ends,dtype=float)
        if not len(ends):return
        line=ends-origin;length=np.linalg.norm(line,axis=1);clear=np.maximum(length-short_m,0.)
        count=int(np.ceil(clear.max()/(self.cell/2)))+1
        if count<2:return
        # The same steps along every reading, each kept only as far as its reading is clear.
        along=np.arange(1,count)*(self.cell/2);keep=along[None,:]<=clear[:,None]
        unit=line/np.maximum(length,1e-9)[:,None];points=(origin+along[None,:,None]*unit[:,None,:])[keep]
        index,inside=self._cells(points);index=np.unique(index[inside],axis=0)
        # Once for each cell at each look, however many readings crossed it: counted is how often it was looked through, not how finely.
        self.passes[index[:,0],index[:,1],index[:,2]]=np.minimum(self.passes[index[:,0],index[:,1],index[:,2]].astype(int)+1,np.iinfo(np.uint16).max)

    def strike(self,points):
        """Readings ended at these points on something the scene does not have."""
        index,inside=self._cells(points);index=index[inside]
        self.struck[index[:,0],index[:,1],index[:,2]]=True

    def empty(self):
        """The cells known to be empty: the body was there, or they were looked through often enough; and no reading ended in them on a thing unaccounted for."""
        return (self.swept|(self.passes>=self.needed))&~self.struck

    def open_at(self,points):
        """Whether each of some points lies in a cell known to be empty. Outside the grid nothing is known."""
        index,inside=self._cells(points);found=np.zeros(len(index),dtype=bool)
        found[inside]=self.empty()[index[inside,0],index[inside,1],index[inside,2]]
        return found

    def boxes(self,cells):
        """Some cells of the grid gathered into boxes, as few as a simple gathering gets: each box as its centre and its half sizes."""
        left=np.asarray(cells,dtype=bool).copy();found=[]
        for i,j,k in np.argwhere(left):
            if not left[i,j,k]:continue
            a=i+1
            while a<self.shape[0] and left[a,j,k]:a+=1
            b=j+1
            while b<self.shape[1] and left[i:a,b,k].all():b+=1
            c=k+1
            while c<self.shape[2] and left[i:a,j:b,c].all():c+=1
            left[i:a,j:b,k:c]=False
            low=self.low+np.array([i,j,k])*self.cell;high=self.low+np.array([a,b,c])*self.cell
            found.append(((low+high)/2,(high-low)/2))
        return found

    def save(self,path):
        np.savez_compressed(path,low=self.low,cell=self.cell,needed=self.needed,swept=self.swept,passes=self.passes,struck=self.struck)

    @classmethod
    def load(cls,path):
        data=np.load(path);space=cls(data["low"],data["low"]+np.array(data["swept"].shape)*float(data["cell"]),float(data["cell"]),int(data["needed"]))
        space.swept=data["swept"];space.passes=data["passes"];space.struck=data["struck"]
        return space


def _reach(config,scene):
    """How far from an anchor it stands on any part of the robot can be."""
    lengths=np.linalg.norm(np.diff(config.points,axis=0),axis=1)
    return float(np.linalg.norm(config.base_tcp_offset))+float(lengths.sum())+_body(config,scene)


def _body(config,scene):
    return settings(config)["body_m"]+max((tooling.reach(name) for name in tooling.mounted(scene).values() if name),default=0.)


def around(scene,config):
    """An empty grid over all the space the robot can get into from the anchors of a scene."""
    limits=settings(config);seats=np.array([anchor.pose[:3,3] for anchor in scene.anchors]);far=_reach(config,scene)+limits["beyond_m"]
    # On whole cells of the scene frame, so that the faces of the cells fall on round figures.
    cell=limits["cell_m"];return Space(np.floor((seats.min(axis=0)-far)/cell)*cell,np.ceil((seats.max(axis=0)+far)/cell)*cell,cell,limits["passes"])


def _solids(scene):
    """The boxes a scene has: its ground and its obstacles, each as a centre, a rotation and half sizes. A cylinder is taken as the box round it."""
    from .surfaces import resolved_obstacles,surface_layout
    ground=surface_layout(scene)["ground"];found=[(np.asarray(ground["position"],dtype=float),np.eye(3),np.asarray(ground["size"],dtype=float))]
    for obstacle in resolved_obstacles(scene):
        if obstacle.get("unseen"):continue
        size=np.asarray(obstacle["size"],dtype=float);half=size if obstacle["type"]=="box" else np.array([size[0],size[0],size[1]])
        found.append((np.asarray(obstacle["position"],dtype=float),Rotation.from_euler("xyz",obstacle.get("rotation_deg",[0,0,0]),degrees=True).as_matrix(),half))
    return found


def known(scene,points,within_m=0.,sightings=None):
    """Which of some points lie on, or within a distance of, what a scene already has: its ground, its obstacles, its anchors.

    ``sightings`` gives the poses of anchors where they have been seen to stand, for those the scene has only a drawing of.
    """
    points=np.asarray(points,dtype=float).reshape(-1,3);found=np.zeros(len(points),dtype=bool)
    for centre,rotation,half in _solids(scene):
        local=np.abs((points-centre) @ rotation)-half
        # Outside a box this is how far off it is; inside, how deep, as a negative distance.
        found|=np.linalg.norm(np.maximum(local,0.),axis=1)+np.minimum(local.max(axis=1),0.)<=within_m
    radius,below,above=ANCHOR_M
    for anchor in scene.anchors:
        for pose in [anchor.pose]+([np.asarray(sightings[anchor.id],dtype=float)] if sightings and anchor.id in sightings else []):
            offset=points-pose[:3,3];along=offset @ pose[:3,2];across=np.linalg.norm(offset-along[:,None]*pose[:3,2],axis=1)
            found|=(np.maximum(across-radius,0.)<=within_m)&(along>=-below-within_m)&(along<=above+within_m)
    return found


def note(space,config,scene,chain,reading=None,sightings=None):
    """Put what one moment tells into a grid: where the body is, and what the range sensor read, if it read anything.

    ``chain`` is the line through the robot's joints from one end to the other, in the scene frame. ``reading`` is a backend's
    range reading: where the sensor is, the way each reading looks, how far off each ended, and which ended on the robot itself.
    """
    limits=settings(config)
    # Room enough round the body that a cell left out is clear of it by the clearance, doubled.
    space.sweep(chain,_body(config,scene)+2*float(config["motion_clearance_m"])+limits["room_m"]+space.cell*np.sqrt(3)/2)
    if reading is None:return
    eye=np.asarray(reading["pose"],dtype=float);far=np.asarray(reading["range_m"],dtype=float);ended=np.isfinite(far)
    ends=eye[:3,3]+(np.asarray(reading["directions"],dtype=float) @ eye[:3,:3].T)*np.where(ended,far,reading["max_m"])[:,None]
    space.look(eye[:3,3],ends,limits["short_m"])
    # A reading that ended on the robot, or on what the scene has, tells of nothing new.
    fresh=ended&~np.asarray(reading["own"],dtype=bool)
    if fresh.any():
        fresh[fresh]=~known(scene,ends[fresh],limits["known_m"],sightings)
        space.strike(ends[fresh])


def _within(grid,scene,config):
    """The cells the robot could get some part of itself into from the anchors of a scene."""
    flat=grid.centres().reshape(-1,3);far=_reach(config,scene)+grid.cell;within=np.zeros(len(flat),dtype=bool)
    for anchor in scene.anchors:within|=np.linalg.norm(flat-anchor.pose[:3,3],axis=1)<=far
    return within.reshape(grid.shape)


def unseen(grid,scene,config):
    """The space not known to be empty, as boxes for a scene: every cell the robot could get into that nobody has looked at, and that is not part of what the scene has."""
    blocked=_within(grid,scene,config)&~grid.empty()&~grid.struck
    # A cell wholly inside the ground or an obstacle is that thing, not space.
    blocked&=~known(scene,grid.centres().reshape(-1,3),-grid.cell*np.sqrt(3)/2).reshape(grid.shape)
    return [[round(float(v),6) for v in (*centre,*half)] for centre,half in grid.boxes(blocked)]


def found(grid):
    """What the readings ended on that the scene does not have, as obstacles for a scene: a box over the cells it was met in. What it is, and its true shape, are for a person to say."""
    return [{"name":f"found_{index}","type":"box","position":[round(float(v),6) for v in centre],"size":[round(float(v),6) for v in half],"found":True,"color":[.85,.2,.55,1]}
            for index,(centre,half) in enumerate(grid.boxes(grid.struck))]
