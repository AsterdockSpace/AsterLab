from __future__ import annotations

import mujoco
import numpy as np
from OpenGL import GL
from .camera_safety import blocked_geometry,occlusion_reason,LENS_AXIAL_OFFSET_M
from .camera_motion import advance


EYE_WIDTH,EYE_HEIGHT=480,320
ROI_SIZE=160


def crop_roi(array,size=ROI_SIZE):
    """Center square crop at native sensor resolution, covering the near-range docking cone."""
    array=np.asarray(array)
    h,w=array.shape[:2];size=min(int(size),h,w)
    top=(h-size)//2;left=(w-size)//2
    return np.ascontiguousarray(array[top:top+size,left:left+size])


class View:
    """One renderer for the window, recordings and headless checks.

    The overview and the end cameras are drawn by the same code into MuJoCo's
    offscreen target. A window presents that target on its own framebuffer;
    everything else reads the pixels back. ``host`` is the object whose GL
    context holds the target; without one the view owns a headless context.
    """

    def __init__(self,physics,width=1100,height=740):
        self.physics=physics
        self.width=max(2,int(width)); self.height=max(2,int(height))
        self.host=None;self._headless=None;self._context=None;self._closed=False;self._look=0
        self.scene=mujoco.MjvScene(physics.model,maxgeom=10000)
        self._eye_scene=mujoco.MjvScene(physics.model,maxgeom=10000)
        self._eye_camera=mujoco.MjvCamera();self._eye_camera.type=mujoco.mjtCamera.mjCAMERA_FIXED
        self.camera=mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.camera)
        self.camera.lookat[:]=[-.05,.18,.55]
        self.camera.distance=2.25
        self.camera.azimuth=135
        self.camera.elevation=-20
        settings=physics.scene.camera
        if "lookat" in settings:self.camera.lookat[:]=settings["lookat"]
        for key in ("distance","azimuth","elevation"):
            if key in settings:setattr(self.camera,key,float(settings[key]))
        self._eye_options=mujoco.MjvOption()
        self._eye_options.geomgroup[3]=False
        self._eye_options.geomgroup[4]=False
        self._eye_options.sitegroup[:]=False
        self._projection=None
        self.ready=False
        self.eye_status={}
        self.options=mujoco.MjvOption()
        self.options.flags[mujoco.mjtVisFlag.mjVIS_JOINT]=False
        self.options.geomgroup[4]=False
        self._follow_enabled=False;self._follow_distance=None;self._distance_chosen=False
        # Where the observer has moved the view to while following: how far its focus stands from the middle of the robot.
        self._follow_offset=np.zeros(3)
        self._reset_target=None
        self._look_velocity=np.zeros(3);self._angle_velocity=np.zeros(2)
        self._robot_bodies=[i for i in range(1,physics.model.nbody) if physics.model.body(i).name.startswith(('gripper_','link_','motor_housing_'))]
        lengths=np.linalg.norm(np.diff(physics.config.points,axis=0),axis=1)
        self._chain_length=float(lengths.sum());cumulative=np.r_[0.,np.cumsum(lengths)]
        self._middle_segment=min(6,int(np.searchsorted(cumulative,self._chain_length/2,side='right')-1))
        self._middle_fraction=(self._chain_length/2-cumulative[self._middle_segment])/lengths[self._middle_segment]
        self._chain_bodies=[physics.model.body(f'link_{i+1}').id for i in range(7)]+[physics.model.body('gripper_B').id]

    @property
    def follow_enabled(self):return self._follow_enabled

    @follow_enabled.setter
    def follow_enabled(self,enabled):
        enabled=bool(enabled)
        if enabled==self._follow_enabled:return
        self.cancel_reset()
        self._follow_enabled=enabled
        self._look_velocity[:]=0;self._follow_offset[:]=0
        if enabled and not self._distance_chosen:
            # Fit once. Subsequent motion, resize and support changes must not
            # overwrite the distance chosen by the operator.
            self._follow_distance=self.follow_distance()
            self.camera.distance=self._follow_distance

    def cancel_reset(self):
        if self._reset_target is not None:
            self._reset_target=None
            self._look_velocity[:]=0;self._angle_velocity[:]=0

    def request_zoom(self,wheel_delta):
        self.cancel_reset()
        self.camera.distance=float(np.exp(np.clip(np.log(self.camera.distance)-float(wheel_delta)/1600,np.log(.6),np.log(9))))
        self._follow_distance=self.camera.distance
        self._distance_chosen=True

    def request_reset(self,settings):
        self.follow_enabled=False;self.cancel_reset()
        self._follow_distance=None;self._distance_chosen=False
        azimuth=float(settings.get('azimuth',135))
        azimuth=self.camera.azimuth+(azimuth-self.camera.azimuth+180)%360-180
        self._reset_target={'lookat':np.asarray(settings.get('lookat',[-.05,.18,.55]),dtype=float),'distance':float(np.clip(settings.get('distance',2.25),.6,9)),
                            'angles':np.array([azimuth,float(np.clip(settings.get('elevation',-20),-self.ELEVATION_DEG,self.ELEVATION_DEG))])}
        self.camera.distance=self._reset_target['distance']
        self._look_velocity[:]=0;self._angle_velocity[:]=0

    def resize(self,width,height):
        """Change overview aspect without stretching or changing eye sensors."""
        width=max(2,int(width));height=max(2,int(height))
        if (width,height)==(self.width,self.height):return False
        self.width=width;self.height=height
        self.ready=False;self._projection=None;return True

    def _target(self):
        """Make the hosting GL context current and return the render target."""
        if self.host is not None:self.host.activate()
        else:
            if self._headless is None:self._headless=mujoco.GLContext(self.width,self.height)
            self._headless.make_current()
        if self._context is not None and self._look!=self.physics.look:
            # The scene was put in another place: what the graphics card holds of its sky, its ground and its haze is made anew, as for a scene just opened.
            self._context.free();self._context=None
        if self._context is None:
            self._context=mujoco.MjrContext(self.physics.model,mujoco.mjtFontScale.mjFONTSCALE_150);self._look=self.physics.look
            if self.host is not None:
                # Creating the context leaves byte-packed pixel transfer set.
                # A host that uploads its own textures expects the default.
                GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT,4);GL.glPixelStorei(GL.GL_PACK_ALIGNMENT,4)
        return self._context

    def release(self):
        """Drop GL objects; the caller has made their context current."""
        if self._context is not None:
            self._context.free();self._context=None

    def _draw(self,scene,width,height):
        target=self._target()
        if width>target.offWidth or height>target.offHeight:
            mujoco.mjr_resizeOffscreen(max(width,target.offWidth),max(height,target.offHeight),target)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN,target)
        mujoco.mjr_render(mujoco.MjrRect(0,0,width,height),scene,target)
        return target

    def _pixels(self,scene,width,height,*,depth=False):
        """Draw a scene off screen and read it back, optionally with linear metric depth (m).

        This happens between the host's own paints: for a recording, or for a
        policy that is shown the end camera. The host's GL state is handed back
        as it was found, or what it paints over the scene next goes missing.
        """
        self._target()
        hosted=self.host is not None
        if hosted:
            bound=int(GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING))
            GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS);GL.glPushClientAttrib(GL.GL_CLIENT_ALL_ATTRIB_BITS)
        try:
            target=self._draw(scene,width,height)
            image=np.empty((height,width,3),dtype=np.uint8)
            zbuf=np.empty((height,width),dtype=np.float32) if depth else None
            GL.glPixelStorei(GL.GL_PACK_ALIGNMENT,1)
            mujoco.mjr_readPixels(image,zbuf,mujoco.MjrRect(0,0,width,height),target)
        finally:
            if hosted:
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER,bound)
                GL.glPopClientAttrib();GL.glPopAttrib()
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER,0);GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER,0)
        rgb=np.ascontiguousarray(image[::-1])
        if not depth:return rgb
        extent=float(self.physics.model.stat.extent)
        near=float(self.physics.model.vis.map.znear)*extent
        far=float(self.physics.model.vis.map.zfar)*extent
        metric=near/np.maximum(1.-np.ascontiguousarray(zbuf[::-1])*(1.-near/far),1e-6)
        return rgb,metric.astype(np.float32)

    def _update_overview(self):
        mujoco.mjv_updateScene(self.physics.model,self.physics.data,self.options,None,self.camera,mujoco.mjtCatBit.mjCAT_ALL,self.scene)
        self._projection=None
        self.ready=True

    def _update_eye(self,end):
        if end not in ("A","B"):
            raise ValueError("第一视角末端只能为 A 或 B")
        self._eye_camera.fixedcamid=self.physics.model.camera(f"eye_{end}").id
        mujoco.mjv_updateScene(self.physics.model,self.physics.data,self._eye_options,None,self._eye_camera,mujoco.mjtCatBit.mjCAT_ALL,self._eye_scene)

    def robot_bounds_points(self,include_payload=False):
        origins=np.asarray(self.physics.data.xpos[self._robot_bodies],dtype=float)
        # Joint/housing origins plus a 60 mm envelope bound every rod and end.
        offsets=np.array([[x,y,z] for x in (-.06,.06) for y in (-.06,.06) for z in (-.06,.06)])
        points=(origins[:,None,:]+offsets[None,:,:]).reshape(-1,3)
        if include_payload and self.physics.scene.prop:
            pose=self.physics.prop_pose();width,thickness,height=self.physics.scene.prop.get('size_m',[.4,.012,.104347826])
            corners=np.array([[x,y,z] for x in (-width/2-.015,width/2+.015) for y in (-thickness/2-.015,thickness/2+.015) for z in (-height/2-.015,height/2+.015)])
            points=np.vstack((points,corners@pose[:3,:3].T+pose[:3,3]))
        return points

    def follow_center(self):
        i=self._middle_segment;f=self._middle_fraction
        return self.physics.data.xpos[self._chain_bodies[i]]*(1-f)+self.physics.data.xpos[self._chain_bodies[i+1]]*f

    def follow_distance(self):
        # Initial framing only: a modest full-chain envelope, without the old
        # extra 0.55 m setback. Wheel zoom can then freely override this fit.
        radius=self._chain_length/2+.06
        if self.physics.scene.prop:
            w,t,h=self.physics.scene.prop.get('size_m',[.4,.012,.104347826])
            radius+=np.linalg.norm([w/2,t/2,h/2])+.06
        vertical=np.deg2rad(float(self.physics.model.vis.global_.fovy))/2
        horizontal=np.arctan(np.tan(vertical)*self.width/self.height)
        return float(np.clip(radius/np.sin(min(vertical,horizontal))*1.12,.6,9))

    def update_camera(self,dt,include_payload=False):
        reset=self._reset_target
        if reset is not None:
            center=reset['lookat']
            angles,self._angle_velocity=advance([self.camera.azimuth,self.camera.elevation],self._angle_velocity,reset['angles'],dt,speed=50,acceleration=120,settle_time=.65)
            self.camera.azimuth,self.camera.elevation=map(float,angles)
        elif self.follow_enabled:
            center=self.follow_center()+self._follow_offset
        else:
            center=None
        if center is not None:
            position,self._look_velocity=advance(self.camera.lookat,self._look_velocity,center,dt,speed=1.2,acceleration=2.4,settle_time=.55)
            self.camera.lookat[:]=position
        if reset is not None:
            if np.linalg.norm(self.camera.lookat-reset['lookat'])<1e-5 and np.max(np.abs(angles-reset['angles']))<.001 and abs(np.log(self.camera.distance/reset['distance']))<1e-5:
                self._reset_target=None;self._look_velocity[:]=0;self._angle_velocity[:]=0

    def update_follow(self,dt,include_payload=False):
        self.update_camera(dt,include_payload)

    def render(self):
        """Overview pixels at the logical viewport size."""
        self._update_overview()
        return self._pixels(self.scene,self.width,self.height)

    def present(self,framebuffer,pixel_ratio=1.,eye=None):
        """Draw the overview at device resolution into the host framebuffer.

        ``eye`` is ``(end, (x, y, width, height))`` in viewport coordinates: the
        end camera's sensor image is shown there, scaled, on top of the overview.
        """
        self._update_overview()
        width=max(2,round(self.width*pixel_ratio));height=max(2,round(self.height*pixel_ratio))
        # The host paints its own overlay afterwards; hand its GL state back intact.
        # The render target is set up before the host's state is saved: MuJoCo
        # configures the context once when it is created, and restoring the
        # host's state must not undo that.
        self._target()
        # Which buffer is drawn to and read from is state of the framebuffer
        # bound, and is saved and restored with the rest. Both happen with the
        # host's framebuffer bound. Creating the context can leave another one
        # bound: where the window's own framebuffer is usable, as on Windows,
        # MuJoCo selects it and its back buffer, and putting "back buffer" back
        # onto the host's framebuffer object is an OpenGL error.
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER,framebuffer)
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS);GL.glPushClientAttrib(GL.GL_CLIENT_ALL_ATTRIB_BITS)
        try:self._present(framebuffer,width,height,pixel_ratio,eye)
        finally:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER,framebuffer)
            GL.glPopClientAttrib();GL.glPopAttrib()
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER,0);GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER,0)

    def _present(self,framebuffer,width,height,pixel_ratio,eye):
        target=self._draw(self.scene,width,height)
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER,target.offFBO)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER,framebuffer)
        GL.glBlitFramebuffer(0,0,width,height,0,0,width,height,GL.GL_COLOR_BUFFER_BIT,GL.GL_NEAREST)
        if eye is not None:
            end,(x,y,w,h)=eye
            self._update_eye(end);self._draw(self._eye_scene,EYE_WIDTH,EYE_HEIGHT)
            # Resolve the multisampled sensor image, then scale it into place.
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER,target.offFBO)
            GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER,target.offFBO_r)
            GL.glBlitFramebuffer(0,0,EYE_WIDTH,EYE_HEIGHT,0,0,EYE_WIDTH,EYE_HEIGHT,GL.GL_COLOR_BUFFER_BIT,GL.GL_NEAREST)
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER,target.offFBO_r)
            GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER,framebuffer)
            left=round(x*pixel_ratio);right=round((x+w)*pixel_ratio)
            top=height-round(y*pixel_ratio);bottom=height-round((y+h)*pixel_ratio)
            GL.glBlitFramebuffer(0,0,EYE_WIDTH,EYE_HEIGHT,left,bottom,right,top,GL.GL_COLOR_BUFFER_BIT,GL.GL_LINEAR)

    #: How far the observer may look down on the scene or up at it from below, degrees from level.
    ELEVATION_DEG=85.

    def orbit(self,azimuth_deg,elevation_deg):
        """Turn the observer about its focus: round it, and over or under it."""
        self.camera.azimuth-=azimuth_deg
        self.camera.elevation=float(np.clip(self.camera.elevation-elevation_deg,-self.ELEVATION_DEG,self.ELEVATION_DEG))

    def observer_axes(self):
        """The observer's right, up and forward, in the world frame."""
        mujoco.mjv_updateCamera(self.physics.model,self.physics.data,self.camera,self.scene)
        self._projection=None
        gl=self.scene.camera[0]
        direction=np.asarray(gl.forward,dtype=float).copy();direction/=np.linalg.norm(direction)
        vertical=np.asarray(gl.up,dtype=float).copy();vertical/=np.linalg.norm(vertical)
        horizontal=np.cross(direction,vertical);horizontal/=np.linalg.norm(horizontal)
        return horizontal,vertical,direction

    def translate_observer(self,right,up,forward):
        """Translate the observer and its focus together in current view axes.

        While the robot is followed the view goes on following: what it is
        moved by is kept as where its focus stands from the middle of the robot.
        """
        delta=np.asarray([right,up,forward],dtype=float)
        if not np.isfinite(delta).all():raise ValueError("观察视角位移无效")
        horizontal,vertical,direction=self.observer_axes()
        moved=delta[0]*horizontal+delta[1]*vertical+delta[2]*direction
        self.camera.lookat[:]+=moved
        if self.follow_enabled:self._follow_offset+=moved

    def render_first_person(self,end,width=EYE_WIDTH,height=EYE_HEIGHT):
        self._update_eye(end)
        self.eye_status[end]=self.first_person_status(end,width,height)
        return self._pixels(self._eye_scene,width,height)

    def render_first_person_rgbd(self,end,width=EYE_WIDTH,height=EYE_HEIGHT):
        """Render the end camera's RGB frame and near-range metric depth map (m) in one pass."""
        self._update_eye(end)
        self.eye_status[end]=self.first_person_status(end,width,height)
        return self._pixels(self._eye_scene,width,height,depth=True)

    def first_person_segmentation(self,end,width=EYE_WIDTH,height=EYE_HEIGHT):
        """Per-pixel (object id, object type) seen by an end camera; -1 is background."""
        self._update_eye(end);scene=self._eye_scene
        flags=(mujoco.mjtRndFlag.mjRND_SEGMENT,mujoco.mjtRndFlag.mjRND_IDCOLOR)
        for flag in flags:scene.flags[flag]=True
        try:image=self._pixels(scene,width,height).astype(np.uint32)
        finally:
            for flag in flags:scene.flags[flag]=False
        segment=image[:,:,0]+image[:,:,1]*(1<<8)+image[:,:,2]*(1<<16)
        lookup=np.full((scene.ngeom+1,2),-1,dtype=np.int32)
        for geom in scene.geoms[:scene.ngeom]:
            if geom.segid!=-1:lookup[geom.segid+1]=(geom.objid,geom.objtype)
        return lookup[segment]

    def first_person_status(self,end,width=480,height=320):
        if end not in ("A","B"):raise ValueError("未知末端相机")
        model,data=self.physics.model,self.physics.data;cid=model.camera(f"eye_{end}").id
        optical=data.cam_xmat[cid].reshape(3,3) @ np.diag([1,-1,-1])
        names=blocked_geometry(self.physics,data.cam_xpos[cid],optical,width=width,height=height,fovy=float(model.cam_fovy[cid]))
        return {"frame_valid":True,"image_replaced":False,"render_policy":"raw_unmasked","geometry_overlap":bool(names),"visibility":"geometry_warning" if names else "clear","blocked_by":names,"reason":("模型光路有重叠，保留原始画面："+occlusion_reason(names)) if names else "","mount_axial_offset_m":float(model.cam_pos[cid,2])*(-1 if end=="A" else 1),"near_clip_m":float(model.vis.map.znear*model.stat.extent)}

    def first_person_calibration(self,end,width=480,height=320,*,status=None):
        cid=self.physics.model.camera(f"eye_{end}").id
        fy=.5*height/np.tan(np.deg2rad(float(self.physics.model.cam_fovy[cid]))/2)
        world=np.eye(4)
        world[:3,:3]=self.physics.data.cam_xmat[cid].reshape(3,3) @ np.diag([1,-1,-1])
        world[:3,3]=self.physics.data.cam_xpos[cid]
        if status is None:
            status=self.first_person_status(end,width,height)
        return {"width":width,"height":height,"intrinsics":[[fy,0,width/2],[0,fy,height/2],[0,0,1]],"camera_optical_to_world":world.tolist(),"camera_name":f"eye_{end}","active_end":end,"projection":"perspective",**status}

    def project(self,point):
        if not self.ready:return None
        world,fy=self._camera_projection()
        local=world[:3,:3].T @ (np.asarray(point)-world[:3,3])
        if local[2]<=.001:return None
        return np.array([self.width/2+fy*local[0]/local[2],self.height/2+fy*local[1]/local[2],local[2]])

    def _camera_projection(self):
        if self._projection is not None:
            return self._projection
        left,right=self.scene.camera
        pos=(np.asarray(left.pos,dtype=float)+np.asarray(right.pos,dtype=float))/2
        forward=np.asarray(left.forward,dtype=float)
        up=np.asarray(left.up,dtype=float)
        forward/=np.linalg.norm(forward); up/=np.linalg.norm(up)
        axis_x=np.cross(forward,up); axis_x/=np.linalg.norm(axis_x)
        r=np.column_stack([axis_x,-up,forward])
        world=np.eye(4); world[:3,:3]=r; world[:3,3]=pos
        near=float(left.frustum_near)
        top=float(left.frustum_top); bottom=float(left.frustum_bottom)
        fy=self.height*near/(top-bottom)
        self._projection=world,fy
        return self._projection

    def calibration(self):
        world,fy=self._camera_projection()
        return {"width":self.width,"height":self.height,"intrinsics":[[fy,0,self.width/2],[0,fy,self.height/2],[0,0,1]],"camera_optical_to_world":world.tolist(),"projection":"perspective; cyclopean camera"}

    def close(self):
        self._closed=True
        if self._context is not None:
            self._target();self.release()
        if self._headless is not None:
            self._headless.free();self._headless=None
