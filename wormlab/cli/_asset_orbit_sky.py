"""Offline cubemap: NASA day/night maps, single-scattered atmospheric light, NASA star map.

48 view samples and a 64-sample sunlight optical-depth lookup table. Normalized
6371 km Earth; fixed artistic exposure, not calibrated radiance or ephemerides.
"""
from pathlib import Path
from functools import lru_cache
import argparse,hashlib,json,sys
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from . import ROOT
from wormlab.environment import EARTH_CENTER,SUN_DIRECTION,SUN_RADIUS_RAD
ATMOSPHERE=1+80/6371
HEIGHTS=np.array([8.,1.2,15.])/6371
BETA_R=np.array([5.802,13.558,33.1])*6.371
BETA_M=3.996*6.371
BETA_O=np.array([.650,1.881,.085])*6.371
GEO_ROTATION=Rotation.from_euler('z',100,degrees=True).as_matrix()@Rotation.from_euler('y',35,degrees=True).as_matrix()

def smooth(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)

def srgb_to_linear(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def display_rgb(x):
    x=np.maximum(x*1.1,0);x=np.clip(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0,1)
    return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)

def densities(radius):
    altitude=np.maximum(radius-1,0)
    return np.stack((np.exp(-altitude/HEIGHTS[0]),np.exp(-altitude/HEIGHTS[1]),np.exp(-((altitude-25/6371)/HEIGHTS[2])**2)),axis=-1)

def extinction(depth):return depth[...,0,None]*BETA_R+depth[...,1,None]*BETA_M*1.1+depth[...,2,None]*BETA_O

@lru_cache(maxsize=1)
def sunlight_lut():
    radius=np.linspace(1,ATMOSPHERE,128,dtype=np.float32)[:,None];mu=np.linspace(-1,1,512,dtype=np.float32)[None,:]
    along=radius*mu;distance=-along+np.sqrt(np.maximum(0,along**2+ATMOSPHERE**2-radius**2))
    depth=np.zeros((*distance.shape,3),dtype=np.float32)
    for f in (np.arange(64)+.5)/64:
        r=np.sqrt(radius**2+(distance*f)**2+2*along*distance*f)
        depth+=densities(r)*(distance/64)[...,None]
    trans=np.exp(-extinction(depth));trans[(mu<0)&(radius**2*(1-mu**2)<1)]=0
    return trans.astype(np.float32)

def bilinear(table,x,y,wrap=False):
    h,w=table.shape[:2];x=np.asarray(x);y=np.asarray(y)
    x=x%w if wrap else np.clip(x,0,w-1.001);y=np.clip(y,0,h-1.001)
    xi=np.floor(x).astype(int);yi=np.floor(y).astype(int);fx=(x-xi)[...,None];fy=(y-yi)[...,None]
    xn=(xi+1)%w if wrap else np.minimum(xi+1,w-1)
    return (table[yi,xi]*(1-fx)+table[yi,xn]*fx)*(1-fy)+(table[yi+1,xi]*(1-fx)+table[yi+1,xn]*fx)*fy

def sun_transmittance(point):
    r=np.linalg.norm(point,axis=-1);mu=(point@SUN_DIRECTION)/r
    return bilinear(sunlight_lut(),(mu+1)*.5*511,(r-1)/(ATMOSPHERE-1)*127)

Image.MAX_IMAGE_PIXELS=None
DAY_MAP='earth/nasa_blue_marble_200412_21600.jpg'
NIGHT_MAP='earth/nasa_black_marble_2016_3km.jpg'
CLOUD_MAP='earth/nasa_clouds_2048.jpg'
STAR_MAP='space/nasa_deep_star_map_16k.jpg'

@lru_cache(maxsize=4)
def source(name):
    """A source image as stored, eight bits a channel. The largest is 700 MB this way and four times that in floating point."""
    return np.asarray(Image.open(ROOT/'assets'/name).convert('RGB'))

def sphere_sample(image,vector):
    """Linear light where a direction falls on an equirectangular map."""
    h,w=image.shape[:2]
    return srgb_to_linear(bilinear(image,(np.arctan2(vector[:,1],vector[:,0])/(2*np.pi)+.5)*w,(.5-np.arcsin(np.clip(vector[:,2],-1,1))/np.pi)*(h-1),wrap=True)/255)

def map_sample(name,normal):return sphere_sample(source(name),normal@GEO_ROTATION.T)

def cloud_field(normal):
    return np.clip(np.mean(map_sample(CLOUD_MAP,normal),axis=-1),0,1)*.85

# The sky as it is: NASA's Deep Star Map, plotted from the Tycho-2 and
# Hipparcos catalogues with the Milky Way. This turn puts the Milky Way's
# band across the sky above the Earth's limb in the default view.
STAR_ROTATION=Rotation.from_euler('xyz',[32,-24,70],degrees=True).as_matrix()
# The map is drawn for print. Its stars are lifted to how a camera exposed for the night side sees them.
STAR_EXPOSURE=4.0

def deep_space(direction):
    """Direction-only spherical sampling keeps all six cube edges continuous."""
    return sphere_sample(source(STAR_MAP),np.asarray(direction)@STAR_ROTATION.T)*STAR_EXPOSURE

def sky_linear(direction,steps=48):
    d=np.asarray(direction,dtype=np.float32).reshape(-1,3)
    color=deep_space(d)
    theta=np.arccos(np.clip(d@SUN_DIRECTION,-1,1))
    disk=smooth((SUN_RADIUS_RAD-theta)/np.deg2rad(.035)+.5)
    glare=.12*np.exp(-(theta/np.deg2rad(1.4))**2)+.014*np.exp(-(theta/np.deg2rad(4.8))**2)
    color+=(disk*25+glare)[:,None]*np.array([1.,.91,.77])
    along=d@EARTH_CENTER;squared=float(EARTH_CENTER@EARTH_CENTER);disc=along**2-(squared-1)
    hit=(disc>=0)&(along>0);ground=np.where(hit,along-np.sqrt(np.maximum(disc,0)),np.inf)
    if np.any(hit):
        normal=d[hit]*ground[hit,None]-EARTH_CENTER
        daylight=map_sample(DAY_MAP,normal);night=map_sample(NIGHT_MAP,normal)
        clouds=cloud_field(normal);cosine=normal@SUN_DIRECTION;trans=sun_transmittance(normal*(1+2e-6))
        illumination=np.maximum(cosine,0)[:,None]*trans;surface=daylight*(1-clouds[:,None])+.82*clouds[:,None]
        lights=np.maximum(night-.008,0)*np.array([1.5,1.02,.58]);twilight=smooth((.045-cosine)/.10)
        surface=surface*(illumination*2.8+np.array([.004,.007,.012]))+lights*twilight[:,None]*(1-.75*clouds[:,None])
        half=SUN_DIRECTION-d[hit];half/=np.linalg.norm(half,axis=1)[:,None]
        ocean=(daylight[:,2]>daylight[:,0]*1.5)&(daylight[:,2]>daylight[:,1]*1.08)
        spec=np.maximum(np.sum(normal*half,axis=1),0)**180*.35*ocean*(1-clouds)
        color[hit]=surface+spec[:,None]*trans
    disc_atmos=along**2-(squared-ATMOSPHERE**2);active=(disc_atmos>=0)&(along>0)
    if np.any(active):
        directions=d[active];dot=along[active];near=dot-np.sqrt(disc_atmos[active]);far=np.minimum(dot+np.sqrt(disc_atmos[active]),ground[active])
        ds=np.maximum(far-near,0)/steps;optical=np.zeros((len(ds),3));radiance=np.zeros_like(optical)
        mu=np.clip(directions@SUN_DIRECTION,-1,1);phase_r=3/(16*np.pi)*(1+mu**2);g=.76
        phase_m=3/(8*np.pi)*(1-g*g)*(1+mu*mu)/((2+g*g)*(1+g*g-2*g*mu)**1.5)
        for i in range(steps):
            point=directions*(near+(i+.5)*ds)[:,None]-EARTH_CENTER;density=densities(np.linalg.norm(point,axis=1));increment=density*ds[:,None]
            trans=np.exp(-extinction(optical+increment*.5))*sun_transmittance(point)
            scattering=density[:,0,None]*BETA_R*phase_r[:,None]+density[:,1,None]*BETA_M*phase_m[:,None]
            radiance+=trans*scattering*ds[:,None]*5.5;optical+=increment
            # Low-frequency diffuse fill approximates higher-order scattering
            # around twilight. Kept separate from the direct-light solution.
            solar_altitude=(point@SUN_DIRECTION)/np.linalg.norm(point,axis=1)
            diffuse=.12*smooth((solar_altitude+.25)/.40)+.002
            radiance+=np.exp(-extinction(optical))*density[:,0,None]*BETA_R*ds[:,None]*diffuse[:,None]
        color[active]=color[active]*np.exp(-extinction(optical))+radiance
    # Optical glare is applied after atmospheric attenuation, as light spread
    # within an exposed sensor. This is an artistic, baked background effect;
    # it does not drive scene lights or modify rendered first-person frames.
    earth_angle=np.arcsin(1/np.linalg.norm(EARTH_CENTER))
    sun_angle=np.arccos(np.clip((EARTH_CENTER/np.linalg.norm(EARTH_CENTER))@SUN_DIRECTION,-1,1))
    visible=smooth((sun_angle-earth_angle+SUN_RADIUS_RAD)/(2*SUN_RADIUS_RAD))
    bloom=(2.8*np.exp(-(theta/np.deg2rad(.72))**2)+.30*np.exp(-(theta/np.deg2rad(2.8))**2)+.028*np.exp(-(theta/np.deg2rad(7.5))**2))*visible
    color+=bloom[:,None]*np.array([1.,.91,.78])
    return color.reshape(direction.shape)

def sky(direction):return np.uint8(np.clip(display_rgb(sky_linear(direction)),0,1)*255+.5)

def build(size=1536):
    atlas=Image.new('RGB',(size,size*6));u=np.linspace(-1+1/size,1-1/size,size,dtype=np.float32)
    for face in range(6):
        for row in range(0,size,96):
            uu,vv=np.meshgrid(u,u[row:row+96]);one=np.ones_like(uu)
            xyz=((one,-vv,-uu),(-one,-vv,uu),(uu,one,vv),(uu,-one,-vv),(uu,-vv,one),(-uu,-vv,-one))[face]
            rays=np.stack(xyz,axis=-1);rays/=np.linalg.norm(rays,axis=-1,keepdims=True);world=rays[...,[0,2,1]].copy();world[...,1]*=-1
            atlas.paste(Image.fromarray(sky(world)),(0,size*face+row))
        print(f'Cubemap face {face+1}/6',flush=True)
    output=ROOT/'assets/orbit_skybox.png';atlas.save(output,optimize=True)
    manifest={'kind':'NASA_earth_with_precomputed_single_scattering','generator':'tools/build_orbit_sky.py','layout':'RLUDFB','gridsize':[6,1],'face_size':size,'earth_center':EARTH_CENTER.tolist(),'sun_direction':SUN_DIRECTION.tolist(),'sun_radius_deg':float(np.rad2deg(SUN_RADIUS_RAD)),'view_integration_steps':48,'sunlight_integration_steps':64,'rayleigh_scale_height_km':8,'mie_scale_height_km':1.2,'atmosphere_height_km':80,'tone_mapping':'ACES approximation + sRGB, fixed exposure','sources_sha256':{name:hashlib.sha256((ROOT/'assets'/name).read_bytes()).hexdigest() for name in (DAY_MAP,NIGHT_MAP,CLOUD_MAP,STAR_MAP)},'limitations':'Fixed-origin directional cubemap, historical NASA day/night/cloud composites; the star field is the real sky but its orientation to the Earth is chosen for the view; direct single scattering plus a low-frequency diffuse approximation. Not ephemerides or calibrated radiance.'}
    manifest['sensor_glare']='Post-attenuation baked optical glare: .72, 2.8, 7.5 degree scales; artistic fixed exposure.'
    manifest['workbench_lighting']='Restored 0.3.5 headlight and overhead light; independent of the decorative solar direction.'
    manifest['deep_space']={'asset':'assets/'+STAR_MAP,'source':'NASA/Goddard Space Flight Center Scientific Visualization Studio, Deep Star Maps (SVS 3895): Tycho-2 and Hipparcos stars with the Milky Way','projection':'2:1 equirectangular in celestial coordinates; direction-only cubemap sampling','rotation_xyz_deg':[32,-24,70],'linear_exposure':STAR_EXPOSURE,'changes_scene_lights':False}
    (ROOT/'assets/orbit_skybox_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(output,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--size',type=int,default=1536);build(parser.parse_args().size)
