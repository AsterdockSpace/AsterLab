"""Open visual geometry for the proposed center-hole optical path.

Collision proxies retain the original inertial/constraint approximation. Both
overview and eye cameras render these same open surfaces, not the filled proxy.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


def values(a):return " ".join(f"{v:.12g}" for v in np.asarray(a).ravel())


class OpticalGeometry:
    def __init__(self,asset,specs):
        self.asset=asset;self.specs=specs;self.meshes={}

    def annulus(self,parent,name,outer,inner,half,*,position=(0,0,0),rotation=None,color=".75 .8 .84 1"):
        key=(outer,inner,half)
        if key not in self.meshes:
            mesh_name=f"optical_ring_{len(self.meshes)}";self.meshes[key]=mesh_name
            n=48;vertices=[];faces=[]
            for z in (-half,half):
                for radius in (outer,inner):
                    for i in range(n):
                        a=i*2*np.pi/n;vertices.append([radius*np.cos(a),radius*np.sin(a),z])
            for i in range(n):
                j=(i+1)%n;bo,bj,bi,bk=i,j,n+i,n+j;to,tj,ti,tk=2*n+i,2*n+j,3*n+i,3*n+j
                faces.extend([[to,tj,tk],[to,tk,ti],[bo,bk,bj],[bo,bi,bk],[bo,bj,tj],[bo,tj,to],[bi,tk,bk],[bi,ti,tk]])
            ET.SubElement(self.asset,"mesh",name=mesh_name,vertex=values(vertices),face=values(faces),smoothnormal="false")
        rotation=np.eye(3) if rotation is None else np.asarray(rotation)
        ET.SubElement(parent,"geom",name=name,type="mesh",mesh=self.meshes[key],pos=values(position),quat=values(Rotation.from_matrix(rotation).as_quat(scalar_first=True)),rgba=color,contype="0",conaffinity="0",mass="0")
        self.specs[name]={"outer":outer,"inner":inner,"half":half,"position":np.asarray(position),"rotation":rotation}
