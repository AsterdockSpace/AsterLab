"""Draw the SVG figures of docs/2.0研发规划.md into docs/images/2.0研发规划.

Four diagrams laid out by hand: the closed loop, the stages and what each
waits for, the layers with their five interfaces, and where each requirement
sits by stage and difficulty. They share the drawing helpers and colours
of the technical proposal's figures.

    python tools/build_plan_figures.py            every figure
    python tools/build_plan_figures.py roadmap    the named ones
"""

import argparse
import math
from pathlib import Path

from .build_tech_figures import BG,BLUE,INK,LINE,MUTE,ORANGE,PURPLE,RED,ROOT,TEAL,Canvas,esc
from wormlab.i18n import tr

FOLDER=ROOT/'docs'/'images'/'2.0研发规划'
GREY='#8E8C83'
# One colour per stage, 0 to 6, used wherever a stage is shown.
STAGES=('#5C5B56',TEAL,BLUE,PURPLE,ORANGE,RED,'#262523')
STAGE_NAMES=('地基','技能','场景','示教','学习','标定','真机')


def colour_of(name):
    """The colour of the stage with this name."""
    return STAGES[STAGE_NAMES.index(name)]


def halo(s,x,y,text,size=11,anchor='middle',fill=MUTE,weight=400):
    """Text that stays readable where a line passes behind it."""
    s.add(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" font-weight="{weight}" stroke="{BG}" stroke-width="5" paint-order="stroke" stroke-linejoin="round">{esc(text)}</text>')


def loop(folder):
    """数据闭环的六个环节，以及它们共用的三样东西。"""
    s=Canvas(960,520,'2.0 的闭环')
    cx,cy,rx,ry=480,270,330,170
    nodes=(('场景与资产','卫星模型 · 故障事件\n任务模板',colour_of('场景')),
           ('示范','人：手柄、拖动示教\n规划器：自动批量生成',colour_of('示教')),
           ('片段库与数据集','同一格式 · 带标签\n标定版本可追溯',colour_of('示教')),
           ('训练','ACT · SmolVLA · π0.5\n独立平台',colour_of('学习')),
           ('策略与技能','策略服务 · 技能库\n任务调度',colour_of('技能')),
           ('执行','安全壳 → 控制器\n仿真 / 影子 / 真机',colour_of('真机')))
    places=[(cx+rx*math.cos(math.radians(a)),cy+ry*math.sin(math.radians(a))) for a in (-150,-90,-30,30,90,150)]
    w,h=190,74
    for (x,y),(nx,ny) in zip(places,places[1:]+places[:1]):
        # From the edge of one box towards the next, clear of both.
        dx,dy=nx-x,ny-y;length=math.hypot(dx,dy);ux,uy=dx/length,dy/length
        reach=min(w/2/abs(ux) if ux else 1e9,h/2/abs(uy) if uy else 1e9)+6
        s.line(x+ux*reach,y+uy*reach,nx-ux*reach,ny-uy*reach,sw=2,arrow=True)
    for (x,y),(title,sub,colour) in zip(places,nodes):s.box(x-w/2,y-h/2,w,h,title,sub,'#fff',colour)
    halo(s,(places[5][0]+places[0][0])/2-12,(places[5][1]+places[0][1])/2+4,'失败与接管回流',11,'end',RED,600)
    halo(s,(places[5][0]+places[0][0])/2-12,(places[5][1]+places[0][1])/2+20,'暴露出的弱点变成新场景',11,'end')
    s.rect(cx-150,cy-52,300,104,'#fff',LINE,10)
    s.text(cx,cy-26,'三样东西全程共用',13,fill=INK,weight=600)
    for i,line in enumerate(('同一种片段格式','同一个安全壳','同一个评测台')):s.text(cx,cy-2+i*20,line,12,fill=MUTE)
    s.text(cx,36,'每转一圈，评测基准上的指标应当可复现地提升',13,fill=MUTE)
    s.save(folder,'loop.svg')


def roadmap(folder):
    """七个阶段的先后，以及可以提前开始的两件事。"""
    s=Canvas(960,430,'阶段路线')
    w,h=150,96
    places={0:(30,70),1:(215,70),2:(400,70),3:(585,70),4:(770,70),5:(770,216),6:(585,216)}
    notes={0:('需求：全部的前提','2.0-α'),1:('需求 7、8','2.1'),2:('需求 9','2.2'),3:('需求 1、2、4','2.3'),
           4:('需求 2、3、4','2.4'),5:('需求 6','2.5'),6:('需求 5','2.0 正式版')}
    for k,(x,y) in places.items():
        s.rect(x,y,w,h,'#fff',STAGES[k],8,2)
        s.rect(x,y,w,26,STAGES[k],STAGES[k],8,0);s.rect(x,y+14,w,12,STAGES[k],STAGES[k],0,0)
        s.text(x+w/2,y+18,f'阶段 {k} · {STAGE_NAMES[k]}',13,fill='#fff',weight=700)
        s.text(x+w/2,y+52,notes[k][0],12,fill=INK);s.text(x+w/2,y+76,notes[k][1],12,fill=STAGES[k],weight=700)
    for a,b in ((0,1),(1,2),(2,3),(3,4)):
        s.line(places[a][0]+w,places[a][1]+h/2,places[b][0],places[b][1]+h/2,sw=2,arrow=True)
    s.line(places[4][0]+w/2,places[4][1]+h,places[5][0]+w/2,places[5][1],sw=2,arrow=True)
    s.line(places[5][0],places[5][1]+h/2,places[6][0]+w,places[6][1]+h/2,sw=2,arrow=True)
    # Teaching waits only for the foundation.
    rail=places[0][1]+h+22
    s.path(f'M{places[0][0]+w/2} {places[0][1]+h} L{places[0][0]+w/2} {rail} L{places[3][0]+40} {rail} L{places[3][0]+40} {places[3][1]+h+2}',stroke=MUTE,dash='6 4',arrow=True)
    halo(s,places[0][0]+w/2+10,rail-7,'示教只依赖地基，人手够时可以提前',11,'start')
    s.text(30,48,'开发顺序：仿真里能做的先做，依赖实物的放到最后',12,'start',INK,600)
    s.rect(30,216,410,96,'#fff',LINE,8,1.5)
    s.text(46,240,'这个顺序的代价',13,'start',INK,700)
    for i,line in enumerate(('反馈率、标定精度、仿真与真实的差距，到阶段 6 才知道','10 Hz 的动作频率在此之前是假设，数据格式为它留余地','各阶段里需要实物的验收条款顺延到阶段 6 一并核对')):
        s.text(46,262+i*19,line,11,'start',MUTE)
    y=350;s.rect(30,y,890,50,'#fff',STAGES[2],8,1.5,'7 5')
    s.text(46,y+22,'内容线：四类卫星外形、模块、故障事件、任务模板',13,'start',STAGES[2],700)
    s.text(46,y+40,'从阶段 0 起持续制作，先做演示用的占位资产，到阶段 2 收口并形成评测基准',11,'start',MUTE)
    s.path(f'M{places[2][0]+w/2} {y} L{places[2][0]+w/2} {places[2][1]+h+2}',stroke=MUTE,dash='6 4',arrow=True)
    s.save(folder,'roadmap.svg')


def architecture(folder):
    """来源、意图、安全壳、控制器、后端五层，以及观测和录制的去向。"""
    s=Canvas(960,560,'2.0 的分层与五个接口')
    old,new,ext=BLUE,ORANGE,GREY
    def bar(y,title,note,colour=new):
        s.rect(30,y,620,30,'#fff7ee' if colour==new else '#eef3f8',colour,6,1.5);s.text(46,y+20,title,13,'start',colour,700);s.text(634,y+20,note,11,'end',MUTE)
    s.text(30,36,'来源',12,'start',MUTE,600)
    for i,(title,sub,colour) in enumerate((('键盘鼠标','1.0 已有',old),('手柄 · 空间鼠标','设备映射',new),('拖动示教','真机',new),('策略客户端','动作块',new),('技能与调度','由 routes 改造',new))):
        s.box(30+i*126,46,116,54,title,sub,'#fff',colour,size=12)
        s.line(88+i*126,100,88+i*126,116,arrow=True)
    bar(118,'意图 Intent','末端旋量 · 关节增量 · 目标位姿 · 技能请求 · 停止')
    s.line(340,148,340,166,arrow=True)
    s.rect(30,168,620,84,'#eef3f8',old,8,1.5);s.text(46,190,'安全壳',13,'start',old,700);s.text(634,190,'任何来源都过同一道检查，拒绝时返回原因',11,'end',MUTE)
    for i,(title,sub) in enumerate((('逆解与姿态','kinematics · posture'),('间隙检查','CollisionChecker'),('路径与速度','planning'),('门控与监视','唯一支撑 · 限位'))):
        s.box(46+i*150,200,138,42,title,sub,'#fff',old,size=12)
    s.line(340,252,340,270,arrow=True)
    s.box(30,272,620,48,'控制器 Controller','状态机加入夹具的夹紧、确认、松开；经后端接口工作（重构）','#fff',old)
    s.line(340,320,340,338,arrow=True)
    bar(340,'后端 Backend','读状态 · 写关节指令 · 开关夹具 · 报告故障')
    for i,(title,sub,colour) in enumerate((('仿真后端','MuJoCo，由 Physics 改造',old),('真机后端','调度 → 驱动 → 总线（CAN）',new),('回放后端','重放一段片段',new))):
        x=30+i*210;s.box(x,392,200,54,title,sub,'#fff',colour,size=12);s.line(x+100,370,x+100,392,arrow=True)
    s.path('M230 419 L240 419',stroke=MUTE);halo(s,235,462,'影子模式：真机为主，仿真同步跟随',11,'middle',TEAL,600)
    s.path('M130 446 L130 452 Q130 456 136 456 M334 456 Q340 456 340 452 L340 446',stroke=TEAL,dash='4 3')
    # What is observed goes up the right-hand side to everything that reads it.
    s.rect(690,118,240,30,'#fff7ee',new,6,1.5);s.text(706,138,'观测 Observation',13,'start',new,700)
    s.path('M650 419 L668 419 Q676 419 676 411 L676 141 Q676 133 684 133 L690 133',arrow=True)
    halo(s,676,300,'状态',11)
    for i,(title,sub,colour) in enumerate((('相机源','仿真渲染 · 实物相机',new),('界面','HUD · 回溯 · 确认',old),('片段 Episode','录制 v3 · 标签 · 标定版本',new))):
        y=168+i*66;s.box(700,y,220,50,title,sub,'#fff',colour,size=12)
    s.line(810,148,810,168,arrow=True);s.line(810,218,810,234,arrow=True);s.line(810,284,810,300,arrow=True)
    s.box(700,378,220,50,'数据与训练平台','数据集 · 训练 · 评测',  '#f4f5f7',ext,size=12);s.line(810,350,810,378,arrow=True)
    s.box(700,452,220,50,'策略服务','模型在独立进程或机器上','#f4f5f7',ext,size=12);s.line(810,428,810,452,arrow=True)
    s.path('M700 477 L672 477 Q664 477 664 469 L664 60 Q664 52 656 52 L536 52 L536 46',stroke=MUTE,dash='5 4');s.path('M534 60 L534 48',stroke=MUTE,arrow=True)
    halo(s,664,520,'动作块回到策略客户端',11,'middle')
    for i,(colour,label) in enumerate(((old,'1.0 已有，扩展或重构'),(new,'新增'),(ext,'独立系统'))):
        s.rect(30+i*190,520,14,14,'#fff',colour,3,2);s.text(52+i*190,532,label,11,'start',MUTE)
    s.save(folder,'architecture.svg')


def priority(folder):
    """九项需求和十一项补充事项，按所在阶段和难度摆放。"""
    s=Canvas(960,510,'需求与补充事项的阶段和难度')
    columns={'小':250,'中':440,'大':630,'特大':820};top,pitch=96,56
    for name,x in columns.items():s.text(x,58,name,13,fill=INK,weight=600)
    s.text(535,34,'难度 →',11,fill=MUTE);s.text(30,58,'阶段',11,'start',MUTE)
    for k,name in enumerate(STAGE_NAMES):
        y=top+k*pitch
        s.circ(42,y-4,7,STAGES[k]);s.text(58,y,f'{k} {name}',13,'start',INK,600)
        if k:s.line(30,y-pitch/2-2,920,y-pitch/2-2,LINE,1)
    for x in (345,535,725):s.line(x,70,x,top+6*pitch+26,LINE,1)
    items=(('B','九轴','地基','中'),
           ('7','技能调度','技能','大'),('F','力觉柔顺','技能','大'),('8','四类动作','技能','特大'),
           ('G','评测基准','场景','中'),('9','真实场景','场景','特大'),
           ('1','手柄','示教','小'),('K','辅助遥操作','示教','小'),('H','数据治理','示教','小'),('2','示教','示教','中'),
           ('J','星上预留','学习','小'),('3','VLA','学习','大'),('4','训练','学习','大'),
           ('6','自动标定','标定','大'),
           ('A','运动学标定','真机','中'),('D','安全','真机','中'),('E','影子模式','真机','中'),
           ('5','真机','真机','大'),('C','反馈率','真机','大'),('I','微重力等效','真机','特大'))
    cells={}
    for item in items:cells.setdefault((item[3],item[2]),[]).append(item)
    for (column,stage),group in cells.items():
        gap=60;start=columns[column]-gap*(len(group)-1)/2;k=STAGE_NAMES.index(stage)
        for i,(label,name,_,_) in enumerate(group):
            x=start+i*gap;y=top+k*pitch
            s.circ(x,y-10,14,STAGES[k] if label.isdigit() else '#fff',STAGES[k],2.5)
            s.text(x,y-5.5,label,12,fill='#fff' if label.isdigit() else STAGES[k],weight=700)
            s.text(x,y+18,name,10,fill=MUTE)
    s.text(30,490,'实心：九项需求',11,'start',MUTE);s.text(140,490,'空心：补充事项',11,'start',MUTE)
    s.save(folder,'priority.svg')


FIGURES={figure.__name__:figure for figure in (loop,roadmap,architecture,priority)}


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description=tr('绘制 docs/2.0研发规划.md 的 SVG 配图'))
    parser.add_argument('names',nargs='*',metavar=tr('图名'),help='只画这些；不给则全部。可选：'+'、'.join(FIGURES))
    parser.add_argument('--out',type=Path,default=FOLDER,help=tr('输出目录，默认 docs/images/2.0研发规划'))
    args=parser.parse_args(argv)
    unknown=[name for name in args.names if name not in FIGURES]
    if unknown:parser.error('没有这张图：'+'、'.join(unknown))
    args.out.mkdir(parents=True,exist_ok=True)
    for name in args.names or FIGURES:
        FIGURES[name](args.out);print('已写入',args.out/(name+'.svg'))
    return 0


if __name__=='__main__':
    raise SystemExit(main())