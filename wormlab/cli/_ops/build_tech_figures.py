"""Draw the SVG figures of docs/技术方案.md into docs/images/技术方案.

The diagrams are laid out by hand here. The data figures are computed from the
application as it is: the posture solutions and their costs, the queries of one
swept segment, the speed profile of one docking move, and one host-restoring
loop. Run it after a change that moves those numbers, and look at the result
before committing it. The screenshots beside these figures are taken by hand.

    python tools/build_tech_figures.py            every figure
    python tools/build_tech_figures.py docking    the named ones
"""

from __future__ import annotations

import argparse
from functools import cache
from pathlib import Path

from wormlab.cli import ROOT
from wormlab.i18n import tr

FOLDER=ROOT/'docs'/'images'/'技术方案'
INK='#141413';MUTE='#5C5B56';LINE='#D8D6CE';BG='#FAF9F5';BLUE='#2f6fb3';TEAL='#17877f';ORANGE='#d9822b';RED='#c8463c';PURPLE='#7a5bb5';PALE='#EFEEE8'
FONT="-apple-system,'PingFang SC','Microsoft YaHei','Noto Sans CJK SC',sans-serif"
def esc(s):return str(s).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
class Canvas:
    """One figure: a light card of fixed size that elements are added to in drawing order."""
    def __init__(s,w,h,title):
        s.w,s.h=w,h;s.e=[f'<title>{esc(title)}</title>',
          f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{INK}"/></marker>'
          f'<marker id="ag" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{MUTE}"/></marker></defs>',
          f'<rect width="{w}" height="{h}" rx="10" fill="{BG}" stroke="{LINE}"/>']
    def add(s,x):s.e.append(x)
    def rect(s,x,y,w,h,fill=PALE,stroke=LINE,rx=6,sw=1,dash=None):
        s.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
    def text(s,x,y,t,size=13,anchor='middle',fill=INK,weight=400):
        s.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" font-weight="{weight}">{esc(t)}</text>')
    def line(s,x1,y1,x2,y2,stroke=INK,sw=1.4,dash=None,arrow=False):
        m='a' if stroke==INK else 'ag'
        s.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"'+(f' stroke-dasharray="{dash}"' if dash else '')+(f' marker-end="url(#{m})"' if arrow else '')+'/>')
    def poly(s,pts,stroke=INK,sw=2,fill='none',dash=None,cap='round'):
        d=' '.join(f'{x:.1f},{y:.1f}' for x,y in pts)
        s.add(f'<polyline points="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="{cap}"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
    def circ(s,x,y,r,fill=INK,stroke='none',sw=1):s.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    def path(s,d,stroke=INK,sw=1.4,fill='none',arrow=False,dash=None):
        m='a' if stroke==INK else 'ag'
        s.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'+(f' stroke-dasharray="{dash}"' if dash else '')+(f' marker-end="url(#{m})"' if arrow else '')+'/>')
    def box(s,x,y,w,h,title,sub=None,fill=PALE,stroke=LINE,tc=INK,size=13):
        s.rect(x,y,w,h,fill,stroke)
        if sub is None:s.text(x+w/2,y+h/2+size*.36,title,size,fill=tc,weight=600)
        else:
            s.text(x+w/2,y+h/2-3,title,size,fill=tc,weight=600)
            for i,l in enumerate(sub.split('\n')):s.text(x+w/2,y+h/2+14+i*15,l,11,fill=MUTE)
    def save(s,folder,name):
        (folder/name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {s.w} {s.h}" width="{s.w}" height="{s.h}" font-family="{FONT}">\n'+'\n'.join(s.e)+'\n</svg>\n',encoding='utf-8')


@cache
def _runtime():
    from wormlab.config import RobotConfig
    from wormlab.kinematics import Kinematics
    from wormlab.scenarios import scene_paths

    cfg = RobotConfig()
    return cfg, Kinematics(cfg), scene_paths()


@cache
def scene01_case():
    """Scene 01 at its start, aiming at the first anchor of its route: every solution and what each costs.

    The costs are the four arm terms of the posture cost, in the order twist, range, travel, lift.
    """
    import numpy as np
    from wormlab.controller import Controller
    from wormlab.posture import INNER_ROLLS, Posture, outward
    from wormlab.scenarios import load_scene

    _, kin, paths = _runtime()
    scene=load_scene(paths[0]);ctl=Controller(scene=scene);q0=ctl.physics.q;anchor=ctl.anchor;target=ctl.demo_target(0)
    post=Posture(kin,'A',anchor,q0,[outward(anchor,'A'),scene.anchor(scene.route[0]).pose[:3,2]])
    sols=post.solutions(target);w=post.weights
    def parts(q):
        off,room=post._room(q)
        return [w.twist*float(q[list(INNER_ROLLS)]@q[list(INNER_ROLLS)]),w.range*float(np.sum(off**2/room)),float(post.sweep@(q-q0)**2),-w.lift*post.lift(q)]
    data=[parts(x.q) for x in sols]
    return scene,q0,anchor,target,post,sols,data


def architecture(folder):
    """模块与两个进程。"""
    s=Canvas(960,560,'WormLab 架构：界面进程与规划子进程')
    s.rect(20,20,560,520,'#F3F2EC',LINE,10);s.text(36,44,'界面进程 · Qt 主线程 · 16 ms 定时器',13,'start',MUTE,600)
    s.rect(620,20,320,520,'#F3F2EC',LINE,10);s.text(636,44,'规划子进程 · planner_process',13,'start',MUTE,600)
    B={}
    def nb(k,x,y,w,h,t,sub,fill='#ffffff',stroke=BLUE):
        B[k]=(x,y,w,h);s.box(x,y,w,h,t,sub,fill,stroke)
    nb('hud',40,64,250,58,'hud · interaction','面板、画布、三维手柄与拾取')
    nb('wb',40,150,250,58,'workbench','主循环、界面状态、暂停与回溯')
    nb('rt',40,236,250,58,'routes','路线、导航、展示牌、回正的步骤')
    nb('ct',40,322,250,58,'controller','状态机、门控、监视、实时跟随',stroke=TEAL)
    nb('ph',40,430,250,70,'scene.Physics','MuJoCo 模型、积分\n伺服与重力前馈',stroke=TEAL)
    nb('vw',330,322,230,58,'rendering.View','唯一渲染器：总览与末端相机',stroke=ORANGE)
    nb('rc',330,236,230,58,'recording','同步录制 · 写盘线程',stroke=ORANGE)
    nb('pn',640,150,280,58,'planning','取解顺序、绕障、对接、速度规划',stroke=PURPLE)
    nb('po',640,250,130,58,'posture','姿态代价与取解',stroke=PURPLE)
    nb('cc',790,250,130,58,'CollisionChecker','间隙与线段检查',stroke=PURPLE)
    nb('ki',640,350,130,58,'kinematics','双向正逆运动学',stroke=PURPLE)
    nb('re',790,350,130,58,'reaction','基座反作用',stroke=PURPLE)
    def down(a,b):
        x,y,w,h=B[a];X,Y,W,H=B[b];s.line(x+w/2,y+h,X+W/2,Y,arrow=True)
    for a,b in (('hud','wb'),('wb','rt'),('rt','ct'),('ct','ph')):down(a,b)
    s.line(290,196,330,250,arrow=True);s.line(290,204,330,336,arrow=True)
    s.path('M445 380 Q445 465 300 465',arrow=True,stroke=MUTE,dash='4 3');s.text(456,440,'读取同一份物理状态',11,'start',MUTE)
    s.line(290,168,640,168,arrow=True,stroke=INK);s.text(465,160,'请求 / 取消（JSON 行）',11,fill=MUTE)
    s.line(640,192,290,192,arrow=True,stroke=INK);s.text(465,208,'进度 / 结果',11,fill=MUTE)
    s.line(705,208,705,250,arrow=True);s.line(855,208,855,250,arrow=True);s.line(705,308,705,350,arrow=True);s.line(770,300,800,350,arrow=True)
    s.path('M270 380 L270 396 Q270 404 278 404 L598 404 Q606 404 606 412 L606 420 Q606 428 614 428 L772 428 Q780 428 780 420 L780 330 Q780 322 786 316 L792 310',stroke=MUTE,dash='4 3',arrow=True)
    s.text(440,398,'实时拖拽在本进程内使用同一个检查器',11,fill=MUTE)
    s.rect(640,440,280,80,'#ffffff',LINE);s.text(780,464,'请求里是完整快照',12,fill=INK,weight=600)
    s.text(780,484,'关节角 · 支撑端 · 场景 · 载荷 · 权重',11,fill=MUTE);s.text(780,502,'基座质量与偏转 · robot.json 摘要',11,fill=MUTE)
    s.save(folder,'architecture.svg')


def gait(folder):
    """尺蠖步态的四个时刻。"""
    s=Canvas(960,250,'尺蠖步态：两端轮流支撑')
    def arch(x0,x1,y,h,ca,cb,la,lb):
        pts=[(x0,y),(x0,y-28),(x0+(x1-x0)*.28,y-h),(x1-(x1-x0)*.28,y-h),(x1,y-28),(x1,y)]
        s.poly(pts,INK,5);[s.circ(px,py,5,'#ffffff',INK,2) for px,py in pts[1:-1]]
        s.rect(x0-13,y-8,26,14,ca,ca,3);s.rect(x1-13,y-8,26,14,cb,cb,3);s.text(x0,y+3,la,10,fill='#ffffff',weight=700);s.text(x1,y+3,lb,10,fill='#ffffff',weight=700)
    def anchors(ox,n,y,on):
        for i in range(n):
            x=ox+i*70;s.rect(x-16,y+8,32,8,'#DDDAD1' if i not in on else '#bfe3df',LINE,2)
    frames=[('① A 支撑，B 摆向下一个锚点',(0,),0,None),('② B 对准并停稳，锁定',(0,2),0,2),('③ 双端稳定 0.25 s 后松开 A',(2,),None,2),('④ B 支撑，A 摆动；如此交替',(2,),None,2)]
    for k,(cap,on,_,__) in enumerate(frames):
        ox=45+k*232;y=170;s.line(ox-25,y+16,ox+185,y+16,LINE,1);anchors(ox,3,y,on)
        if k==0:
            s.poly([(ox,y),(ox,y-28),(ox+30,y-95),(ox+85,y-110),(ox+118,y-70),(ox+122,y-42)],INK,5)
            s.rect(ox-13,y-8,26,14,TEAL,TEAL,3);s.text(ox,y+3,'A',10,fill='#fff',weight=700);s.rect(ox+109,y-48,26,14,BLUE,BLUE,3);s.text(ox+122,y-37,'B',10,fill='#fff',weight=700)
            s.path(f'M{ox+126} {y-30} Q{ox+136} {y-14} {ox+140} {y-12}',stroke=MUTE,dash='3 3',arrow=True)
        elif k==1:arch(ox,ox+140,y,100,TEAL,BLUE,'A','B')
        elif k==2:
            arch(ox,ox+140,y,100,'#A3A198',BLUE,'A','B');s.text(ox-30,y-14,'松开',11,fill=RED,weight=600)
        else:
            s.poly([(ox+140,y),(ox+140,y-28),(ox+112,y-95),(ox+60,y-108),(ox+38,y-66),(ox+44,y-40)],INK,5)
            s.rect(ox+127,y-8,26,14,BLUE,BLUE,3);s.text(ox+140,y+3,'B',10,fill='#fff',weight=700);s.rect(ox+31,y-46,26,14,TEAL,TEAL,3);s.text(ox+44,y-35,'A',10,fill='#fff',weight=700)
        s.text(ox+80,225,cap,12,fill=INK)
    s.text(480,30,'一端夹住锚点作支撑，另一端摆到下一个锚点；新端确认稳定后才释放旧端',13,fill=MUTE)
    s.save(folder,'gait.svg')


def geometry(folder):
    """零位下的连杆，以及平面拱形与扭转姿态的对比。"""
    import numpy as np

    config, kin, _ = _runtime()
    s=Canvas(960,480,'连杆几何：零位与平面拱形')
    p=config.points*1000
    sc=.34;ox=130;oy=425
    P=[(ox+a[0]*sc,oy-a[2]*sc) for a in p]
    s.text(165,34,'零位（XZ 平面）',13,fill=INK,weight=600)
    names=['J1','J2','J3','J4','J5','J6','J7'];kind=[TEAL,ORANGE,TEAL,ORANGE,TEAL,ORANGE,TEAL]
    s.circ(40,58,6,'#fff',TEAL,3);s.text(52,62,'滚转：J1 J3 J5 J7，沿 Z 向连杆',11,'start',MUTE)
    s.circ(40,80,6,'#fff',ORANGE,3);s.text(52,84,'俯仰：J2 J4 J6，沿 X 向短杆',11,'start',MUTE)
    s.poly(P,INK,6)
    for i in range(7):
        x,y=P[i];s.circ(x,y,7,'#fff',kind[i],3)
        my=(P[i][1]+P[i+1][1])/2;L=int(round(np.linalg.norm(p[i+1]-p[i])))
        if p[i+1][0]==p[i][0]:s.text(ox+34+16,my+4,f'{names[i]} · {L} mm',11,'start',kind[i],600)
        else:s.text(ox-16,my+4,f'{names[i]} · {L} mm',11,'end',kind[i],600)
    s.text(P[0][0],P[0][1]+26,'A 端',12,fill=TEAL,weight=700);s.text(P[7][0],P[7][1]-14,'B 端',12,fill=BLUE,weight=700)
    s.line(340,20,340,460,LINE,1)
    def planar(q):
        pts=kin.local(np.deg2rad(q))[0]*1000
        c=pts-pts.mean(0);u,sv,vt=np.linalg.svd(c);a=c@vt[0];b=c@vt[1]
        if a[-1]<a[0]:a=-a
        if b[3]-(b[0]+b[-1])/2<0:b=-b
        return a-(a.min()+a.max())/2,b-b.min(),sv[2]
    for col,(q,title,note) in enumerate((([0,45,0,90,0,45,0],'J3 = J5 = 0：平面拱形','三根俯仰轴平行，整条臂在一个平面内'),([0,45,70,90,-50,45,0],'J3 = 70°，J5 = −50°：扭转','俯仰轴不再平行，臂离开平面'))):
        cx=500+col*300;a,b,off=planar(q);k=.27;base=330
        pts=[(cx+x*k,base-y*k) for x,y in zip(a,b)]
        s.text(cx,34,title,13,fill=INK,weight=600);s.text(cx,54,note,11,fill=MUTE)
        s.line(cx-135,base+14,cx+135,base+14,LINE,2)
        s.poly(pts,INK if col==0 else '#8E8C83',6)
        for i in range(7):s.circ(pts[i][0],pts[i][1],6.5,'#fff',kind[i],3)
        s.text(cx,base+42,'最佳拟合平面外的偏离：0 mm' if col==0 else f'最佳拟合平面外的偏离：{off:.0f} mm（奇异值）',11,fill=TEAL if col==0 else RED,weight=600)
    s.rect(360,400,580,56,'#fff',LINE);s.text(650,424,'姿态代价的“中段扭转”项就是 q₃² + q₅²：它为零 ⇔ 平面拱形',12,fill=INK,weight=600)
    s.text(650,443,'J1、J7 只决定这个平面朝哪里、末端怎么转',11,fill=MUTE)
    s.save(folder,'geometry.svg')


def posture_solutions(folder):
    """场景 01 一个目标的全部逆解：前三名的姿态和各解的代价构成。"""
    import numpy as np

    _, kin, _ = _runtime()
    scene,q0,anchor,target,post,sols,data=scene01_case()
    s=Canvas(960,600,'同一目标的 11 个逆解及其代价构成')
    s.text(30,36,'场景 01：同一个末端目标，11 个不同的逆解',14,'start',INK,600)
    along=target[:3,3]-anchor[:3,3];along[2]=0;along/=np.linalg.norm(along);lat=np.cross([0,0,1],along)
    K=330
    def proj(pt,cx,cy):
        d=pt-anchor[:3,3];return cx+(d@along+.45*(d@lat))*K,cy-(d[2]+.25*(d@lat))*K
    for n,(idx,cap,colr) in enumerate(((0,'第 1 名：平面拱形，肘部朝外',TEAL),(1,'第 2 名：拱向表面',RED),(2,'第 3 名：肘部同样高，但中段扭转',ORANGE))):
        cx=70+n*305;cy=235
        wp=kin.world(sols[idx].q,'A',anchor).points
        s.text(cx+95,72,cap,13,fill=colr,weight=600)
        s.text(cx+95,92,f'合计 {sum(data[idx]):.1f} · 肘部 {post.lift(sols[idx].q)*1000:+.0f} mm · J3 / J5 = {np.rad2deg(sols[idx].q[2]):.0f}° / {np.rad2deg(sols[idx].q[4]):.0f}°',11,fill=MUTE)
        s.line(cx-40,cy,cx+230,cy,LINE,1.5,'5 4')
        s.text(cx+232,cy-6,'两端连线',10,'end',MUTE)
        pts=[proj(x,cx,cy) for x in wp];s.poly(pts,colr,5)
        for x,y in pts[1:-1]:s.circ(x,y,4.5,'#fff',colr,2)
        s.circ(*pts[0],7,TEAL);s.circ(*pts[-1],7,BLUE);s.text(pts[0][0],pts[0][1]+22,'A',11,fill=TEAL,weight=700);s.text(pts[-1][0],pts[-1][1]+22,'B',11,fill=BLUE,weight=700)
    s.line(20,330,940,330,LINE,1)
    bx=80;by=545;bw=58;top=110;k=1.35
    cols=[PURPLE,ORANGE,BLUE,TEAL];labs=['中段扭转','关节余量','到达代价','肘部抬离（向下为加分）']
    s.text(30,358,'代价构成（按合计排序）',13,'start',INK,600)
    for v in (25,50,75,100):
        s.line(bx-10,by-v*k,bx+11*bw,by-v*k,LINE,1);s.text(bx-16,by-v*k+4,str(v),10,'end',MUTE)
    s.text(bx-16,by+4,'0',10,'end',MUTE)
    for i,d in enumerate(data):
        x=bx+i*bw+8;up=by;room=top
        for v,c in zip(d[:3],cols):
            h=min(v,room);room-=h
            if h>0:s.rect(x,up-h*k,bw-20,h*k,c,c,0,0);up-=h*k
        if d[3]<0:s.rect(x,by,bw-20,-d[3]*k,cols[3],cols[3],0,0)
        elif room>0:
            h=min(d[3],room);s.rect(x,up-h*k,bw-20,h*k,'#8fd0c9','#8fd0c9',0,0);up-=h*k
        tot=sum(d);s.text(x+(bw-20)/2,up-6,f'{tot:.0f}'+('（截断）' if tot>top else ''),11,fill=INK,weight=600)
        s.text(x+(bw-20)/2,by+30,f'#{i+1}',10,fill=MUTE)
    s.line(bx-10,by,bx+11*bw,by,INK,1)
    for i,(c,l) in enumerate(zip(cols,labs)):
        s.rect(bx+11*bw+30,by-120+i*24,12,12,c,c,2,0);s.text(bx+11*bw+48,by-110+i*24,l,11,'start',INK)
    s.save(folder,'posture_solutions.svg')


def posture_pipeline(folder):
    """取解的五个步骤。"""
    s=Canvas(960,230,'取解流程：多起点、下滑、排序、精修')
    steps=[('19 个起点','当前姿态 · 平面化 · 翻面\n16 个标准拱形',BLUE),('到达目标','阻尼最小二乘\n去重（差 5° 以内合并）',BLUE),('沿零空间下滑','末端不动，代价下降\n牛顿步，逐步拉回目标',PURPLE),('按代价排序','同一极小点合并\n从好到差',ORANGE),('精修与复核','续解到 1e-7 m\n限位 + 间隙检查',TEAL)]
    for i,(t,sub,c) in enumerate(steps):
        x=24+i*186;s.box(x,56,160,84,t,sub,'#fff',c)
        if i<4:s.line(x+160,98,x+186,98,arrow=True)
    s.text(480,34,'Posture.solutions(target)：对一个目标约 0.15 s',13,fill=MUTE)
    # A family of solutions and the step along it.
    s.path('M400 200 C 440 168, 500 172, 560 200',stroke=PURPLE,sw=2);s.circ(416,190,4,PURPLE);s.circ(480,177,5,'#fff',PURPLE,2)
    s.path('M420 186 Q446 174 470 177',stroke=INK,arrow=True)
    s.text(580,188,'曲线：满足同一末端位姿的一族解（冗余自由度）',11,'start',MUTE);s.text(580,206,'空心点：这一族里代价最低的位置',11,'start',MUTE)
    s.save(folder,'posture_pipeline.svg')


def cost_shapes(folder):
    """关节余量项的屏障曲线和到达代价的力臂系数。"""
    import numpy as np

    _, kin, _ = _runtime()
    s=Canvas(960,300,'关节余量的屏障形状与到达代价的力臂系数')
    x0,y0,W,H=70,250,380,190;half=190
    s.text(x0+W/2,32,'关节余量：o² / (1 − (o/190°)²)',13,fill=INK,weight=600)
    s.line(x0,y0,x0+W,y0,INK,1);s.line(x0,y0,x0,y0-H,INK,1)
    ymax=100
    pts=[]
    for d in np.linspace(0,186,200):
        o=np.deg2rad(d);v=o*o/(1-(d/half)**2);pts.append((x0+d/190*W,y0-min(v,ymax)/ymax*H))
        if v>ymax:break
    s.poly(pts,ORANGE,2.5)
    s.line(x0+W,y0,x0+W,y0-H,RED,1.2,'4 3');s.text(x0+W,y0-H-6,'限位 190°',10,fill=RED)
    for d in (0,45,90,135,180):s.text(x0+d/190*W,y0+16,f'{d}°',10,fill=MUTE);s.line(x0+d/190*W,y0,x0+d/190*W,y0+4,INK,1)
    for v in (25,50,75,100):s.text(x0-6,y0-v/ymax*H+4,str(v),10,'end',MUTE);s.line(x0,y0-v/ymax*H,x0+W,y0-v/ymax*H,LINE,1)
    for d in (90,150,180):
        o=np.deg2rad(d);v=o*o/(1-(d/half)**2);s.circ(x0+d/190*W,y0-v/ymax*H,4,'#fff',ORANGE,2);s.text(x0+d/190*W-8,y0-v/ymax*H-8,f'{v:.0f}',11,'end',INK,600)
    s.text(x0+W/2,y0+36,'偏离量程中点的角度',11,fill=MUTE)
    x1=540;s.text(x1+180,32,'到达代价系数 1 + r²（A 端支撑）',13,fill=INK,weight=600)
    L=kin.lengths;reach=[L[i+1:].sum() for i in range(7)]
    for i,r in enumerate(reach):
        bx=x1+i*52;h=(1+r*r)/2.4*H
        s.rect(bx,y0-h,34,h,BLUE,BLUE,2,0);s.rect(bx,y0-1/2.4*H,34,1/2.4*H,'#9cc0e6','#9cc0e6',2,0)
        s.text(bx+17,y0-h-6,f'{1+r*r:.2f}',11,fill=INK,weight=600);s.text(bx+17,y0+16,f'J{i+1}',11,fill=MUTE);s.text(bx+17,y0+32,f'{r:.2f} m',10,fill=MUTE)
    s.line(x1-8,y0,x1+7*52,y0,INK,1)
    s.rect(x1+250,60,12,12,'#9cc0e6','#9cc0e6',2,0);s.text(x1+268,70,'转角本身',11,'start',MUTE);s.rect(x1+250,80,12,12,BLUE,BLUE,2,0);s.text(x1+268,90,'扫掠（力臂²）',11,'start',MUTE)
    s.text(x1+180,y0+50,'下排为该关节到活动端一侧的臂长',10,fill=MUTE)
    s.save(folder,'cost_shapes.svg')


def conservative_advance(folder):
    """场景 04 里一条擦过柱体的线段上，保守推进实际做的查询。"""
    import numpy as np
    from wormlab.controller import Controller
    from wormlab.scenarios import load_scene
    from wormlab.scene import CollisionChecker

    config, _, paths = _runtime()
    sc4=load_scene(paths[3]);c4=Controller(scene=sc4)
    ch=CollisionChecker(config,'A',c4.anchor,sc4)
    # Of the segments from the starting posture that pass, the one that comes nearest the pillars.
    best=None;qa=c4.physics.q
    for j1 in range(-170,171,5):
        for j2 in range(-60,61,10):
            for j4 in (-60,-30,0,30,60):
                qb=qa+np.deg2rad([j1,j2,0,j4,0,0,0])
                if not config.in_limits(qb) or abs(j1)<40:continue
                a,b=qa,qb;coarse=[ch.spare(a+(b-a)*t)[0] for t in np.linspace(0,1,61)]
                mn=min(coarse)
                if mn<=0.0005 or mn>.02 or coarse[0]<.03 or coarse[-1]<.03 or not ch.edge(a,b):continue
                if best is None or mn<best[0]:best=(mn,a.copy(),b.copy())
    _,a,b=best
    # The queries the checker makes in sweeping it, and a dense sampling to set them against.
    travel=float(ch._reach['A']@np.abs(b-a));f=0.;q=[]
    while True:
        sp,_=ch.spare(a+(b-a)*f);q.append((f,sp))
        if f>=1 or sp<0:break
        f=min(1.,f+max(sp,ch.MIN_ADVANCE_M)/travel)
    dense=[(t,ch.spare(a+(b-a)*t)[0]) for t in np.linspace(0,1,481)]
    span=float(np.rad2deg(np.max(np.abs(b-a))))
    s=Canvas(960,330,'连续间隙检查：保守推进的查询位置')
    x0,y0,W,H=80,270,820,190;ymax=max(v for _,v in dense)*1000*1.1
    s.text(x0,34,f'场景 04 中一条从柱体旁擦过的线段（最大关节变化 {span:.0f}°，最快点路程上界 {travel*1000:.0f} mm）：{len(q)} 次查询',13,'start',INK,600)
    s.line(x0,y0,x0+W,y0,INK,1);s.line(x0,y0,x0,y0-H,INK,1)
    s.poly([(x0+t*W,y0-max(v,0)*1000/ymax*H) for t,v in dense],BLUE,2.5)
    for f,sp in q:
        X=x0+f*W;Y=y0-sp*1000/ymax*H;s.line(X,y0,X,Y,ORANGE,1);s.circ(X,Y,3,ORANGE)
    for v in np.arange(0,ymax,10)[1:]:s.line(x0,y0-v/ymax*H,x0+W,y0-v/ymax*H,LINE,1);s.text(x0-6,y0-v/ymax*H+4,f'{v:.0f}',10,'end',MUTE)
    s.text(x0-6,y0+4,'0',10,'end',MUTE);s.text(x0,y0+18,'a',12,fill=INK,weight=600);s.text(x0+W,y0+18,'b',12,fill=INK,weight=600);s.text(x0+W/2,y0+18,'线段进度 s',11,fill=MUTE)
    s.text(x0-46,y0-H/2,'富余间隙 / mm',11,fill=MUTE);s.e[-1]=s.e[-1].replace('<text ',f'<text transform="rotate(-90 {x0-46} {y0-H/2})" ')
    s.line(x0+W-250,50+12,x0+W-226,62,BLUE,2.5);s.text(x0+W-220,66,'富余间隙（密集采样，仅作对照）',11,'start',MUTE)
    s.circ(x0+W-238,84,3,ORANGE);s.text(x0+W-220,88,'实际查询：下一步 = 富余间隙 ÷ 路程上界',11,'start',MUTE)
    s.text(x0+W/2,y0-H-2,'45 mm 是距离查询的视界：更远只知道“至少这么多”',10,fill=MUTE)
    s.text(x0+W/2,y0+44,'离障碍远时一步跨得大，贴近时自动变密；两次查询之间不可能出现更近的位形',12,fill=INK)
    s.save(folder,'conservative_advance.svg')


def docking(folder):
    """对接的退出、预对准、停稳和接近。"""
    s=Canvas(960,400,'对接规划：退出、预对准、停稳、接近')
    gy=330;s.line(40,gy,920,gy,LINE,8)
    def socket(x,label):
        s.rect(x-26,gy-26,52,22,'#DDDAD1',MUTE,3);s.line(x-18,gy-4,x-18,gy,MUTE,3);s.line(x+18,gy-4,x+18,gy,MUTE,3);s.text(x,gy+26,label,12,fill=INK,weight=600)
        s.line(x,gy-30,x,gy-170,MUTE,1,'5 4')
    ax,ox_,tx=130,380,690
    socket(ax,'支撑锚点');socket(ox_,'旧锚点（活动端还坐在里面）');socket(tx,'目标锚点')
    hy=gy-26-100
    s.poly([(ax,gy-26),(ax,gy-62),(ax+50,gy-170),(ax+140,gy-205),(ax+215,gy-185),(ox_-6,hy-24),(ox_,hy)],'#A3A198',4,dash='1 7');s.text(ax+130,gy-216,'机械臂',11,fill=MUTE)
    s.line(ox_,gy-30,ox_,hy,TEAL,4);s.path(f'M{ox_} {gy-60} L{ox_} {hy+6}',stroke=INK,arrow=True)
    s.text(ox_+14,gy-70,'① 沿轴线退出 80 mm',12,'start',TEAL,600)
    s.path(f'M{ox_} {hy} C {ox_+80} {hy-80}, {tx-80} {hy-80}, {tx} {hy}',stroke=BLUE,sw=4);s.path(f'M{tx-22} {hy-20} L{tx-3} {hy-3}',stroke=INK,arrow=True)
    s.text((ox_+tx)/2,hy-72,'② 预对准：关节空间直连或绕障',12,fill=BLUE,weight=600)
    s.circ(tx,hy,7,'#fff',ORANGE,3);s.text(tx+16,hy+4,'停稳 0.25 s · 门控 1.5 mm / 1°',12,'start',ORANGE,600)
    s.line(tx,hy+8,tx,gy-30,RED,4);s.path(f'M{tx} {gy-56} L{tx} {gy-32}',stroke=INK,arrow=True)
    s.text(tx+16,gy-74,'③ 沿轴线直线接近 80 mm',12,'start',RED,600);s.text(tx+16,gy-56,'每 5 mm 一个路点',11,'start',MUTE);s.text(tx+16,gy-40,'偏离 ≤ 0.3 mm / 0.5°',11,'start',MUTE)
    s.line(tx-50,hy,tx-50,gy-26,MUTE,1);s.line(tx-56,hy,tx-44,hy,MUTE,1);s.line(tx-56,gy-26,tx-44,gy-26,MUTE,1);s.text(tx-58,gy-74,'80 mm',11,'end',MUTE)
    s.rect(40,22,880,36,'#fff',LINE);s.text(480,45,'规划顺序与执行顺序相反：先为最终对接姿态取解，沿直线退到 80 mm 得到预对准姿态，再为它找路',12,fill=INK,weight=600)
    s.save(folder,'docking.svg')


def trajectory(folder):
    """场景 01 第二步的速度曲线，关节速度上限取 30 °/s 以看清加减速。"""
    import numpy as np
    from wormlab.planning import plan

    config, _, _ = _runtime()
    scene,q0,anchor,target,post,sols,data=scene01_case()
    # At the default 3 °/s the ramps are too short to see; the shape is the same.
    slow=config.vmax;config.vmax=np.deg2rad(30)
    # The second step begins with the free end still seated in the anchor it left, so it has all three stages.
    r0=plan(config,q0,target,'A',anchor,scene=scene)
    anchorB=scene.anchor(scene.route[0]).mate('B')
    r1=plan(config,r0.trajectory.points[-1],scene.anchor(scene.route[1]).mate('A'),'B',anchorB,scene=scene)
    tr=r1.trajectory;T=tr.duration
    ts=np.linspace(0,T,900);sp=[np.rad2deg(np.max(np.abs(tr.sample(t)[1]))) for t in ts]
    s=Canvas(960,300,'速度规划：一次对接的路径速度曲线')
    x0,y0,W,H=80,240,820,160;vm=np.rad2deg(config.vmax)
    s.text(x0,34,f'场景 01 第二步，关节速度上限调到 30 °/s：{len(tr.points)} 个路点，{T:.1f} s',13,'start',INK,600)
    cols={'withdrawal':('#d8efec','① 退出'),'prealignment':('#dbe8f6','② 预对准'),'approach':('#f6dcd9','③ 接近')}
    for st in r1.diagnostics['stages']:
        a=x0+st['start_s']/T*W;b=x0+st['end_s']/T*W;s.rect(a,y0-H,b-a,H,cols[st['kind']][0],'none',0,0);s.text((a+b)/2,y0-H+16,cols[st['kind']][1],11,fill=INK,weight=600)
    s.line(x0,y0,x0+W,y0,INK,1);s.line(x0,y0,x0,y0-H,INK,1)
    s.line(x0,y0-vm/(vm*1.25)*H,x0+W,y0-vm/(vm*1.25)*H,RED,1,'4 3');s.text(x0+W,y0-vm/(vm*1.25)*H-5,f'速度上限 {vm:.0f} °/s',10,'end',RED)
    s.poly([(x0+t/T*W,y0-v/(vm*1.25)*H) for t,v in zip(ts,sp)],BLUE,2.2)
    ap=r1.diagnostics['approach_start_s'];X=x0+ap/T*W
    s.line(X,y0,X,y0+10,ORANGE,1.5);s.text(X,y0+24,'停稳点（重复路点，0.25 s）',11,fill=ORANGE,weight=600)
    for t in np.arange(0,T,1 if T<20 else 10):s.text(x0+t/T*W,y0+14,f'{t:.0f}',10,fill=MUTE) if abs(x0+t/T*W-X)>60 else None
    s.text(x0+W,y0+38,'时间 / s',11,'end',MUTE);s.text(x0-8,y0+4,'0',10,'end',MUTE)
    s.text(x0+W/2,y0+48,'只在起点、终点和停稳点减到零；直线段上每 5 mm 一个路点，方向不变，不减速通过',12,fill=INK)
    s.save(folder,'trajectory.svg');config.vmax=slow


def state_machine(folder):
    """控制器的五个状态。"""
    s=Canvas(960,360,'控制器状态机')
    N={'IDLE':(400,150,150,56,TEAL),'MOVING':(90,60,150,56,BLUE),'TRANSFER':(90,240,150,56,BLUE),'JOGGING':(700,60,150,56,BLUE),'HELD':(700,240,150,56,RED)}
    for k,(x,y,w_,h,c) in N.items():s.box(x,y,w_,h,k,{'IDLE':'单端支撑，等待指令','MOVING':'执行规划轨迹','TRANSFER':'双端固定，等新端稳定','JOGGING':'实时跟随 / 关节点动','HELD':'停止并保持现有锚点'}[k],'#fff',c)
    def arr(d,label,lx,ly,anchor='middle',c=INK):
        s.path(d,arrow=True,stroke=c)
        for i,l in enumerate(label.split('\n')):
            s.add(f'<text x="{lx}" y="{ly+i*15}" font-size="11" text-anchor="{anchor}" fill="{MUTE}" stroke="{BG}" stroke-width="5" paint-order="stroke" stroke-linejoin="round">{esc(l)}</text>')
    arr('M400 160 L240 96','执行：起点一致\n路径复检通过',318,150,'middle')
    arr('M240 74 Q350 66 430 150','到位并停稳 0.2 s',350,62)
    arr('M400 196 L240 258','请求换支撑\n已对准且停稳',318,204,'middle')
    arr('M240 282 Q350 290 430 206','双端稳定 0.25 s\n释放旧端',372,274,'middle')
    arr('M550 160 L700 96','拖拽 / 按键 / 点动',636,150,'middle')
    arr('M700 74 Q600 66 520 150','到达并停稳',598,62)
    arr('M775 116 L775 240','监视触发或停止',786,182,'start')
    arr('M700 258 L550 196','恢复：单端支撑\n姿态通过检查',636,204,'middle')
    s.path('M165 296 L165 326 Q165 336 175 336 L765 336 Q775 336 775 326 L775 300',stroke=RED,dash='5 4');s.path('M775 304 L775 297',stroke=RED)
    s.add(f'<path d="M769 306 L775 296 L781 306z" fill="{RED}"/>')
    s.path('M60 116 L60 326 Q60 336 70 336 L175 336',stroke=RED,dash='5 4');s.path('M60 116 L60 88 L90 88',stroke=RED,dash='5 4')
    s.add(f'<text x="470" y="340" font-size="11" text-anchor="middle" fill="{RED}" stroke="{BG}" stroke-width="6" paint-order="stroke">MOVING、TRANSFER、JOGGING 都可能 → HELD：Esc、超时、锚定偏差、穿入、越限</text>')
    s.save(folder,'state_machine.svg')


def reaction_loop(folder):
    """一个搜索出的回正回环，以及基座转角在回环中的变化。"""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from wormlab.reaction import Reaction
    from wormlab.scene import CollisionChecker, Physics

    config, _, _ = _runtime()
    scene,q0,anchor,target,post,sols,data=scene01_case()
    rc=Reaction(Physics(config,scene,collision_only=True),'A',anchor,500.)
    chk=CollisionChecker(config,'A',anchor,scene)
    # The first of these turns that a clear loop exists for.
    found=None
    for needed in ([0,np.deg2rad(-.5),0],[0,0,np.deg2rad(.5)],[np.deg2rad(.5),0,0]):
        found=rc.counter(q0,np.array(needed),chk,config.limits)
        if found:break
    corners,_=found
    tot=Rotation.identity();prog=[0.];ang=[np.zeros(3)];dist=0
    for a,b in zip(corners[:-1],corners[1:]):
        n=max(1,int(np.ceil(np.max(np.abs(b-a))/np.deg2rad(2))))
        for i in range(n):
            tot=tot*Rotation.from_rotvec(rc.turn(a+(b-a)*i/n,a+(b-a)*(i+1)/n));dist+=np.rad2deg(np.max(np.abs(b-a)))/n
            prog.append(dist);ang.append(np.rad2deg(tot.as_rotvec()))
    ang=np.array(ang);ji=[int(np.argmax(np.abs(corners[1]-corners[0]))),int(np.argmax(np.abs(corners[2]-corners[1])))]
    da=np.rad2deg(corners[1]-corners[0])[ji[0]];db=np.rad2deg(corners[2]-corners[1])[ji[1]]
    s=Canvas(960,320,'回正回环：机械臂回到原姿态，基座没有回到原处')
    bx,by=60,90;sq=150
    s.text(bx+sq/2+20,40,'关节空间里的一个回环',13,fill=INK,weight=600)
    cs=[(bx+20,by+sq),(bx+20+sq,by+sq),(bx+20+sq,by),(bx+20,by),(bx+20,by+sq)]
    for (a,b),c in zip(zip(cs[:-1],cs[1:]),(BLUE,ORANGE,BLUE,ORANGE)):s.line(a[0],a[1],b[0]-(6 if b[0]>a[0] else -6 if b[0]<a[0] else 0),b[1]-(6 if b[1]>a[1] else -6 if b[1]<a[1] else 0),c,3);
    for i,(a,b) in enumerate(zip(cs[:-1],cs[1:])):
        mx,my=(a[0]+b[0])/2,(a[1]+b[1])/2;s.path(f'M{mx-(b[0]-a[0])*.05:.0f} {my-(b[1]-a[1])*.05:.0f} L{mx+(b[0]-a[0])*.05:.0f} {my+(b[1]-a[1])*.05:.0f}',arrow=True)
    s.circ(cs[0][0],cs[0][1],6,TEAL);s.text(cs[0][0]-8,cs[0][1]+20,'起点 = 终点',11,'start',TEAL,600)
    s.text(bx+20+sq/2,by+sq+38,f'J{ji[0]+1}：{da:+.0f}°，再转回',11,fill=BLUE,weight=600);s.text(bx+sq+34,by+sq/2,f'J{ji[1]+1}：{db:+.0f}°',11,'start',ORANGE,600)
    x0,y0,W,H=380,260,530,180
    s.text(x0+W/2,40,'基座转角随回环推进（场景 01，基座 500 kg）',13,fill=INK,weight=600)
    lo,hi=ang.min(),ang.max();pad=(hi-lo)*.1;lo-=pad;hi+=pad
    Y=lambda v:y0-(v-lo)/(hi-lo)*H
    s.line(x0,Y(0),x0+W,Y(0),INK,1);s.line(x0,y0,x0,y0-H,INK,1)
    for k,(c,l) in enumerate(((RED,'绕 X'),(TEAL,'绕 Y'),(BLUE,'绕 Z'))):
        s.poly([(x0+p/prog[-1]*W,Y(v)) for p,v in zip(prog,ang[:,k])],c,2.2);s.line(x0+20+k*80,y0-H-8,x0+40+k*80,y0-H-8,c,2.5);s.text(x0+46+k*80,y0-H-4,l,11,'start',MUTE)
    acc=0
    for a,b in zip(corners[:-1],corners[1:]):
        acc+=np.rad2deg(np.max(np.abs(b-a)));s.line(x0+acc/prog[-1]*W,y0,x0+acc/prog[-1]*W,y0-H,LINE,1,'3 3')
    for v in (lo+pad,0,hi-pad):s.text(x0-6,Y(v)+4,f'{v:.2f}°',10,'end',MUTE)
    end=ang[-1];kmax=int(np.argmax(np.abs(end)))
    s.circ(x0+W,Y(end[kmax]),5,'#fff',INK,2);s.text(x0+W-8,y0-H+16,f'回到原姿态时净转角 {np.linalg.norm(end):.2f}°',12,'end',INK,700)
    s.text(x0+W/2,y0+22,f'回环累计关节转角（共 {prog[-1]:.0f}°）',11,fill=MUTE)
    s.text(x0+W/2,y0+44,'去程和回程时机械臂的伸展不同，基座的响应不同，所以一圈下来有净转角',12,fill=INK)
    s.save(folder,'reaction_loop.svg')


def render_path(folder):
    """窗口、录制和检查共用的绘制路径。"""
    s=Canvas(960,300,'一条渲染路径')
    s.box(30,110,150,70,'物理状态','MjModel / MjData','#fff',TEAL)
    s.box(230,110,190,70,'rendering.View','总览场景 + 末端相机场景\nmjr_render','#fff',ORANGE)
    s.box(470,110,170,70,'MuJoCo 离屏帧缓冲','多重采样','#fff',ORANGE)
    s.box(700,40,230,62,'窗口画布','glBlitFramebuffer · 原生像素','#fff',BLUE)
    s.box(700,118,230,62,'QPainter 叠加层','标签、手柄、准星、轨迹线','#fff',BLUE,)
    s.box(700,214,230,62,'读回像素','录制 · 无窗口检查','#fff',PURPLE)
    s.line(180,145,230,145,arrow=True);s.line(420,145,470,145,arrow=True)
    s.path('M640 130 L670 130 Q680 130 680 120 L680 81 Q680 71 690 71 L700 71',arrow=True);s.line(815,102,815,118,arrow=True)
    s.path('M640 160 L670 160 Q680 160 680 170 L680 235 Q680 245 690 245 L700 245',arrow=True)
    s.text(815,196,'显示层：不进入读回的像素',11,fill=RED,weight=600)
    s.text(330,214,'投影与拾取也用这台相机',11,fill=MUTE);s.path('M325 180 L325 200',stroke=MUTE)
    s.text(480,30,'窗口、录制、检查调用同一段绘制代码；差别只在最后一步是拷到屏幕还是读回内存',13,fill=MUTE)
    s.save(folder,'render_path.svg')


FIGURES={figure.__name__:figure for figure in (architecture,gait,geometry,posture_solutions,posture_pipeline,cost_shapes,conservative_advance,docking,trajectory,state_machine,reaction_loop,render_path)}


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description=tr('绘制 docs/技术方案.md 的 SVG 配图'))
    parser.add_argument('names',nargs='*',metavar=tr('图名'),help='只画这些；不给则全部。可选：'+'、'.join(FIGURES))
    parser.add_argument('--out',type=Path,default=FOLDER,help=tr('输出目录，默认 docs/images/技术方案'))
    args=parser.parse_args(argv)
    unknown=[name for name in args.names if name not in FIGURES]
    if unknown:parser.error('没有这张图：'+'、'.join(unknown))
    args.out.mkdir(parents=True,exist_ok=True)
    for name in args.names or FIGURES:
        FIGURES[name](args.out);print('已写入',args.out/(name+'.svg'))
    return 0


if __name__=='__main__':
    raise SystemExit(main())