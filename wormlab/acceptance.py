from __future__ import annotations

from datetime import datetime,timezone,timedelta
import html
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from .config import ROOT,RobotConfig
from .controller import Controller
from .kinematics import Kinematics,pose_error,transform
from .recording import Recorder,export_npz,validate_episode
from .rendering import View
from .report_font import caption_font
from . import __version__


def child_environment():
    # Windows console codepages must not decide the encoding of captured logs.
    return {**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'}


def check_interfaces(report):
    out=ROOT/'outputs'
    for key,command,result_path,logname,timeout in (
        ('gui',[sys.executable,'-m','wormlab','--smoke-gui'],out/'gui_smoke.json','gui_output.txt',50),
        ('hud',[sys.executable,str(ROOT/'tools/verify_hud_v040.py')],out/'hud_v040/verification.json','hud_output.txt',60)):
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',env=child_environment(),timeout=timeout)
        (out/logname).write_text(result.stdout+result.stderr,encoding='utf-8')
        report[key]=json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else {'success':False}
        if result.returncode!=0:report[key]['success']=False
    report['skybox']=json.loads((ROOT/'assets/orbit_skybox_manifest.json').read_text(encoding='utf-8'))


def acceptance_success(report):
    bench=report['benchmark']
    return bool(report['tests']['returncode']==0 and report['hud'].get('success') and report['gui'].get('success') and report['docking_camera']['success'] and bench['ik_successes']==bench['ik_total'] and bench['recording']['success'] and bench['support_transfers']==2 and len(report['scenarios'])==len(list((ROOT/'scenes').glob('*.json'))) and all(row['success'] for row in report['scenarios']))


def benchmark():
    c=Controller();kin=Kinematics(c.config);rng=np.random.default_rng(20261109)
    anchor=transform(position=c.config["root_position_m"])
    trials=[]
    for support in ("A","B"):
        for i in range(20):
            # Held-out goal configurations define known-reachable pose targets;
            # the solver receives only the target transform and the home seed.
            q=c.config.home+rng.uniform(-.32,.32,7)
            target=kin.free_pose(q,support,anchor)
            r=kin.solve(target,c.config.home,support,anchor)
            trials.append({"support":support,"case":i,"success":r.success,"position_error_mm":r.position_error_m*1000,"orientation_error_deg":float(np.rad2deg(r.orientation_error_rad)),"elapsed_s":r.elapsed_s,"attempts":r.attempts})
    view=View(c.physics,960,640)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    recorder=Recorder(c.config,task="离线验收：双向对接与 A-B-A 交接",output=ROOT/"outputs"/"acceptance_episode",replace=True)
    frames=[];last_sample=-1.;legs=[]
    font=caption_font(18)
    def sample():
        nonlocal last_sample
        if c.physics.data.time-last_sample<.099:
            return
        pixels=view.render()
        recorder.capture(c.snapshot(),pixels,view.calibration())
        frame=Image.fromarray(pixels).resize((720,480))
        draw=ImageDraw.Draw(frame)
        draw.rectangle((0,0,720,37),fill=(16,27,35))
        draw.text((12,7),f"WormLab | {c.support} 端支撑 | {c.phase} | t={c.physics.data.time:.2f}s",font=font,fill=(210,235,229))
        frames.append(frame)
        last_sample=float(c.physics.data.time)
    sample()
    try:
        from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER,GL_VERSION
        graphics={name:(glGetString(key) or b"unknown").decode("ascii",errors="replace") for name,key in (("vendor",GL_VENDOR),("renderer",GL_RENDERER),("version",GL_VERSION))}
    except Exception as exc:
        graphics={"query_error":str(exc)}
    for leg in range(2):
        c.set_target(c.demo_target(leg))
        result=c.plan_target()
        if not result.success:
            raise RuntimeError(result.message)
        c.execute(result)
        for _ in range(8000):
            c.step();sample()
            if c.phase!="MOVING":break
        if c.phase!="IDLE" or not c.last_execution or not c.last_execution["success"]:
            raise RuntimeError("动态轨迹验收失败："+c.message)
        legs.append({"leg":leg+1,"support":c.support,"planner":result.method,"planning_time_s":result.elapsed_s,"collision_checks":result.collision_checks,**c.last_execution})
        c.request_transfer()
        # The controller ends a handover itself, by completing it or by stopping on a timeout.
        while c.phase=="TRANSFER":
            c.step();sample()
        if c.phase!="IDLE":
            raise RuntimeError("支撑交接验收失败："+c.message)
    c.step(150);sample()
    final_pixels=view.render()
    Image.fromarray(final_pixels).save(ROOT/"outputs"/"simulation_final.png")
    frames[0].save(ROOT/"outputs"/"walking_demo.gif",save_all=True,append_images=frames[1:],duration=100,loop=0)
    path=recorder.close(c.events,outcome="simulation_success")
    validation=validate_episode(path);export_npz(path)
    view.close()
    return {"ik_trials":trials,"ik_successes":sum(r["success"] for r in trials),"ik_total":len(trials),"ik_max_position_error_mm":max(r["position_error_mm"] for r in trials),"ik_max_orientation_error_deg":max(r["orientation_error_deg"] for r in trials),"dynamic_legs":legs,"support_transfers":sum(e["kind"]=="support_transferred" for e in c.events),"final_support":c.support,"episode":str(path),"recording":validation,"animation_frames":len(frames),"graphics":graphics,"events":c.events}


def make_report_legacy(report):
    e=html.escape
    status="通过" if report["success"] else "未通过"
    tests=report.get("tests",{})
    bench=report.get("benchmark",{})
    labels={
        "test_legacy_reference_matches":"与原显示模型的参考姿态一致",
        "test_mujoco_and_independent_kinematics_agree":"MuJoCo 与独立运动学双向一致",
        "test_pose_ik_on_unseen_targets[A]":"A 端支撑的未见位姿逆解",
        "test_pose_ik_on_unseen_targets[B]":"B 端支撑的未见位姿逆解",
        "test_position_only_ik_escapes_display_zero_singularity":"从显示零位奇异构型求位置逆解",
        "test_unreachable_target_is_rejected":"拒绝超出最大伸展范围的目标",
        "test_target_pose_and_units":"位置、朝向和单位校验",
        "test_collision_categories[obstacle]":"场景障碍物碰撞检测",
        "test_collision_categories[ground]":"地面碰撞检测",
        "test_collision_categories[self]":"非相邻杆段自碰撞检测",
        "test_limits_and_nonfinite_are_rejected":"拒绝关节越限和非法数字",
        "test_rrt_finds_path_when_direct_interpolation_collides":"直接路径受阻时重新规划绕障",
        "test_trajectory_obeys_velocity_acceleration_and_continuity":"轨迹速度、加速度与连接连续性",
        "test_planning_refuses_colliding_start":"拒绝碰撞中的规划起点",
        "test_full_dynamic_two_leg_cycle_and_gravity_projection":"双向动力学、换支撑及重力补偿",
        "test_refuse_sole_support_release_and_distant_attachment":"唯一支撑保护与远距离对接拒绝",
        "test_hold_cancels_motion_preserves_anchor_and_invalidates_plan":"停止运动并保持锚点",
        "test_changed_start_and_support_invalidate_execution":"起点或支撑变化后拒绝旧规划",
        "test_target_update_during_motion_is_rejected":"运动过程中拒绝修改目标",
        "test_synchronized_episode_roundtrip":"同步图像、状态与数据导出",
        "test_duplicate_time_and_tampering_are_rejected":"拒绝重复时间与数据篡改"
    }
    rows="".join(f"<tr><td>{e(labels.get(row['name'],row['name']))}</td><td class='{ 'ok' if row['success'] else 'bad' }'>{'通过' if row['success'] else '失败'}</td></tr>" for row in tests.get("cases",[]))
    legs="".join(f"<tr><td>第 {r['leg']} 段，{r['support']} 端支撑</td><td>{r['position_error_m']*1000:.3f} mm</td><td>{np.rad2deg(r['orientation_error_rad']):.3f}°</td><td>{r['planning_time_s']:.3f}s</td></tr>" for r in bench.get("dynamic_legs",[]))
    references=[("需求与验收范围","../docs/需求与验收范围.md"),("技术方案与选型","../docs/技术方案.md"),("用户验收步骤","../docs/验收操作手册.md"),("第二阶段 VLA 实验方案","../docs/VLA实验方案.md"),("机器可读报告","acceptance_report.json"),("真实窗口检查","gui_smoke.json")]
    links=" · ".join(f"<a href='{url}'>{e(label)}</a>" for label,url in references)
    content=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WormLab 离线验收报告</title>
<style>body{{margin:0;background:#f3f4f1;color:#172a32;font:16px/1.7 'Microsoft YaHei UI',sans-serif}}main{{max-width:1040px;margin:36px auto;padding:32px 40px;background:white}}h1{{font-size:32px;margin:4px 0 8px}}h2{{margin-top:30px;font-size:22px}}.eyebrow{{letter-spacing:.1em;color:#52717d}}.summary{{background:#e4f3eb;padding:18px;border-left:4px solid #20765a}}.limit{{background:#fff5df;padding:18px}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #dfe5e5}}th{{background:#edf2f3}}.ok{{color:#15744c}}.bad{{color:#a22}}img{{max-width:100%;height:auto}}a{{color:#176c83}}pre{{white-space:pre-wrap;word-break:break-word;font-size:12px}}.small{{color:#536b75;font-size:13px}}@media print{{body{{background:white}}main{{margin:0;padding:0}}}}</style>
<main><div class="eyebrow">XINGWU / WORMLAB / OFFLINE ACCEPTANCE</div><h1>尺蠖机器人离线控制验收：{status}</h1><p class="small">生成时间：{e(report['generated_local'])}（香港时间） · 项目版本 0.1.0</p>
<div class="summary">自动测试 {tests.get('passed',0)} / {tests.get('total',0)} 项通过；位姿逆解 {bench.get('ik_successes',0)} / {bench.get('ik_total',0)} 个保留目标通过；双向支撑交接 {bench.get('support_transfers',0)} 次。<br>实际窗口演示及图像/状态录制：{'通过' if report.get('gui',{}).get('success') else '未通过'}。</div>
<p>{links}</p><h2>可验收的行为</h2><p>输入末端位置和朝向，完成逆解、限位与采样碰撞检查、轨迹时间参数化，再由 MuJoCo 执行。支持 A/B 两端分别作为支撑、受位姿门控的理想锚定、停止保持、后台规划，以及同步 RGB/状态记录和 NPZ 导出。</p>
<div class="limit"><strong>本次结果仅代表离线仿真。</strong> 几何参考自附件显示模型；质量、惯量、驱动和限位尚未实物标定。目标锚座由用户声明；锁紧机构按真机的扭矩夹紧流程建模，接触位置、刚度和摩擦是假设，锁住之后用理想固定约束承载；未验证真实夹持、滑移、承载或在轨环境。本版本没有 VLA 权重推理或训练，不将规划算法称为 VLA。</div>
<h2>双向动力学执行</h2><table><thead><tr><th>阶段</th><th>末端位置误差</th><th>朝向误差</th><th>规划耗时</th></tr></thead><tbody>{legs}</tbody></table><p class="small">误差来自 MuJoCo 反馈，合格条件为位置 &lt;2.5mm、朝向 &lt;2° 并停稳。碰撞检查按关节边采样，不是连续碰撞证明。</p>
<img src="walking_demo.gif" alt="双向移动与换支撑的物理仿真录屏"><h2>真实窗口检查</h2><img src="ui_acceptance.png" alt="实际运行窗口截图"><h2>测试明细</h2><table><thead><tr><th>检查项目</th><th>结果</th></tr></thead><tbody>{rows}</tbody></table>
<h2>同步数据</h2><p>{bench.get('recording',{}).get('samples',0)} 组样本，{bench.get('recording',{}).get('images',0)} 张 RGB 图像；校验和、时间递增与七轴字段检查{'通过' if bench.get('recording',{}).get('success') else '未通过'}。</p><pre>{e(bench.get('episode',''))}</pre>
<h2>环境与复验</h2><pre>{e(json.dumps(report.get('environment',{}),ensure_ascii=False,indent=2))}</pre><p>双击 START.bat 打开控制台；双击 CHECK.bat 重新生成本报告。完整操作步骤见验收手册。</p><p class="small">若测试失败，本报告保留失败状态；不得仅凭演示图认定通过。</p></main></html>"""
    (ROOT/"outputs"/"acceptance_report.html").write_text(content,encoding="utf-8")


def make_report(report):
    e=html.escape
    version=e(report.get("version",__version__))
    tests=report.get("tests",{});scenes=report.get("scenarios",[]);gui=report.get("gui",{})
    performance_rows=''.join(f"<tr><td>{e(r['name'])}</td><td>{r['baseline_seconds']:.3f} s</td><td>{r['optimized_seconds']:.3f} s</td><td>{r['speedup']:.1f} 倍</td></tr>" for r in report.get('performance_comparison',{}).get('cases',[]))
    performance_section=(f"<h2>0.3.5 → 0.3.7 规划性能</h2><p>六组完全相同输入，各重复三次，以下为包含模型创建、逆解和碰撞的实测规划时间中位数，不使用整段轨迹缓存。复杂姿态与绕障仍可能需要更长时间。</p><table><tr><th>任务</th><th>优化前</th><th>优化后</th><th>提速</th></tr>{performance_rows}</table><p><a href='performance_v036/baseline.json'>优化前原始数据</a> · <a href='performance_v036/optimized_v037.json'>优化后原始数据</a> · <a href='performance_v036/inputs.json'>固定输入</a> · <a href='../docs/0.3.6更新说明.md'>优化方法和复现方式</a></p>" if performance_rows else '')
    scenario_rows="";gallery=""
    for row in scenes:
        state="通过" if row["success"] else "未通过"
        error="—" if row.get("max_position_error_mm") is None else f"{row['max_position_error_mm']:.3f}mm"
        scenario_rows+=f"<tr><td>{e(row['name'])}</td><td class={'ok' if row['success'] else 'bad'}>{state}</td><td>{row['completed_cycles']} / {row['required_cycles']}</td><td>{row['support_transfers']}</td><td>{row['rrt_plans']}</td><td>{error}</td></tr>"
        folder=f"scenarios/{row['id']}"
        validation=row["recording"]
        gallery+=f"<section><h3>{e(row['name'])}</h3><p>{row['completed_legs']} 段动作 · 仿真 {row['sim_seconds']:.1f}s · 两种活动末端视角均已记录</p><div class='pair'><figure><img src='{folder}/overview.png' alt='场景总览'><figcaption>总览</figcaption></figure><figure><img src='{folder}/first_person.png' alt='活动末端第一视角'><figcaption>最终活动末端原始第一视角</figcaption></figure></div><p><a href='{folder}/preview.gif'>查看约 5 倍速抽帧预览</a> · <a href='{folder}/result.json'>单场景完整结果</a> · {validation['samples']} 组同步样本 / {validation.get('first_person_images',0)} 张第一视角图像（原始保留 {validation.get('raw_first_person_images',0)} / 替换 {validation.get('replaced_first_person_images',0)}）</p></section>"
        if row["id"]=="transition":gallery+=f"<p><a href='{folder}/logo_closeup.png'>查看举牌近景与原图贴图</a></p>"
    rows="".join(f"<tr><td>{e(row['name'])}</td><td class={'ok' if row['success'] else 'bad'}>{'通过' if row['success'] else '失败'}</td></tr>" for row in tests.get("cases",[]))
    labels={"keyboard_translation":"WASDQE 平移","keyboard_rotation":"Shift + WASDQE 旋转","gizmo_translation":"鼠标坐标轴拖拽移动","gizmo_rotation":"鼠标坐标轴拖拽旋转","anchor_edit":"锚点位置编辑","anchor_rotation":"锚点朝向编辑","scene_save_reload":"自定义场景保存与重载","first_person_switch":"活动末端相机自动切换","registered_anchor_handoff":"只能对接已存在锚点","selected_anchor_navigation":"点击前往所选锚点并完成对接","stop_preserves_support":"停止保留支撑约束"}
    labels.update({"keyboard_translation":"Shift + WASDQE 末端位置","keyboard_rotation":"Ctrl + WASDQE 末端角度","observer_translation":"无修饰键移动观察视角","observer_six_directions":"观察视角上下左右前后","observer_during_task":"运行期间移动观察视角","keyboard_alt_fine_all_modes":"Alt 叠加三种模式微调","keyboard_live_modifier_switch":"按住方向键时切换修饰键","keyboard_disable_clears_hold":"关闭控制后清除按住状态","keyboard_text_focus_protected":"输入框焦点保护","keyboard_label":"启用按键控制名称"})
    labels.update({'viewport_adapts_and_picking_aligns':'总览宽高适配与锚点选取对齐','smooth_follow_frames_robot_without_moving_it':'整机取景且不改变机器人状态','manual_pan_exits_follow':'手动平移时退出跟随','planning_counts_live':'规划期间实时显示计算次数','planning_counts_complete':'保留完整规划统计','follow_moving_all_inside':'运动中平滑跟随并保持整机入画'})
    labels['mouse_wheel_keeps_follow_and_remembers_distance']='实际滚轮缩放保留跟随并记住距离'
    gui_rows="".join(f"<tr><td>{label}</td><td class={'ok' if gui.get(key) else 'bad'}>{'通过' if gui.get(key) else '未通过'}</td></tr>" for key,label in labels.items())
    status="通过" if report["success"] else "未通过"
    scope_note=f"<p class='limit'>{e(report['verification_scope'])}</p>" if report.get("verification_scope") else ""
    hud_section=''
    if report.get('hud',{}).get('success'):
        hud_section="<h2>全视口半透明 HUD 与轨道星空</h2><p>总览铺满窗口，仪表悬浮于真实场景之上。左侧操控，右侧导航与锚点概览，底部保留末端原始图像、七轴角度和紧凑事件日志。面板可收起，F10 净景、F11 全屏；滚轮缩放继续保持跟随。字体以可读为先。</p><img src='hud_v040/hud_orbit.png' alt='实际原生 HUD 窗口与新星空，手动调低俯仰角以展示地球边缘'><p>已检查 1100×720、1280×900、1600×900 的布局、真实透明混合、数值可读宽度、锚点点选、面板收起、全屏与恢复。中央空白处直接接收三维交互，没有透明整屏控件挡住鼠标。录制仍来自独立渲染器，画面中不写入 HUD。星云为项目原创背景，保留稳定灯光。</p><p><a href='hud_v040/verification.json'>HUD 验证数据</a> · <a href='hud_v040/skybox_orbit_sheet.png'>多方向星空</a> · <a href='../docs/0.4.0更新说明.md'>0.4.0 操作说明</a></p>"
    docking_rows=""
    for row in scenes:
        d=row.get("docking",{})
        error=d.get("max_actual_lateral_error_mm")
        lateral="—" if error is None else f"{error:.3f} mm"
        docking_rows+=f"<tr><td>{e(row['name'])}</td><td>{d.get('prealigned_legs',0)} / {d.get('dock_legs',0)}</td><td>{d.get('already_seated_handoffs',0)}</td><td>{d.get('feedback_gate_events',0)}</td><td>{lateral}</td></tr>"
    computation_rows=''
    for row in scenes:
        stats=[p.get('diagnostics',{}).get('computations',{}) for p in row.get('plans',[])]
        values=[sum(s.get(k,0) for s in stats) for k in ('ik_calls','optimizer_attempts','residual_evaluations','fk_calls','collision_checks','rrt_extensions')]
        computation_rows+='<tr><td>'+e(row['name'])+'</td>'+''.join(f'<td>{v:,}</td>' for v in values)+'</tr>'
    computation_section=f"<h2>规划计算统计与返程优化</h2><p>界面常驻区按次记录逆解、优化初值、实际残差计算、FK、全部碰撞位姿和 RRT 扩展。残差统计实际函数调用；当前使用解析梯度和局部续解；各项有嵌套关系，不相加为一个总次数。下表为本轮各场景全部规划的累计值。</p><table><tr><th>场景</th><th>逆解</th><th>优化初值</th><th>残差</th><th>FK</th><th>碰撞位姿</th><th>RRT 扩展</th></tr>{computation_rows}</table><p>返程目标若正是仍然到位的旧末端，直接验证支撑交接，不再退出和重插；仍保留位姿、停稳、双端稳定和唯一支撑保护。</p><h2>自适应视口与可选平滑跟随</h2><p>总览比例随窗口变化，投影、坐标轴、锚点选取和录制参数同步。顶部“平滑跟随整机”平稳移动观察中心，默认取景更近；滚轮调整并记住距离，保持跟随。姿态与窗口变化不强制缩放；手动平移或双击恢复视角才退出跟随。末端相机仍保留原有传感器比例及标定。天空盒新增地球边缘初升太阳与暖色光晕。</p>"
    approach_section=f"<h2>观察控制与轨道天空盒</h2><p>W/S 前进与后退，A/D 左右，Q/E 上下；Alt 可叠加微调。Shift 加同键按画面里的前后左右上下移动末端，Ctrl 加同键绕场景坐标轴转动末端。</p><img src='orbit_overview.png' alt='轨道地球弧面、大气边缘与星空背景'><p class='sub'>程序化天空盒是视觉背景；地面碰撞、重力和机械约束仍属于当前地面仿真条件。</p><h2>80 mm 预对准与直线对接</h2><p>每段锚点任务先到朝外法线 80 mm 的预对准位置，保持朝向并停稳，再沿轴向直线接近。交接后旧端先沿旧锚点法线退出；通道失败时停止，保留支撑，不回退到直接关节空间冲向锚点。</p><table><tr><th>场景</th><th>已预对准 / 移动对接段数</th><th>已到位直接交接</th><th>实际反馈门控次数</th><th>最大实际通道偏差</th></tr>{docking_rows}</table><p class='sub'>预对准反馈门槛：1.5 mm / 1° / 2°每秒；直线通道实际偏差门槛 1.5 mm、朝向 2°。采样碰撞检查不等于连续碰撞证明。</p>"
    body=f"""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>WormLab {version} 场景与交互验收</title>
<style>body{{margin:0;background:#f1f3f2;color:#19313a;font:16px/1.7 'Microsoft YaHei UI',sans-serif}}main{{max-width:1100px;margin:32px auto;padding:34px 42px;background:white}}h1{{font-size:31px;margin:6px 0}}h2{{margin-top:32px;font-size:23px}}h3{{font-size:19px}}.sub{{color:#58727b;font-size:13px}}.summary{{padding:19px;background:#e5f4ec;border-left:4px solid #227451}}.limit{{padding:17px;background:#fff4db}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #dfe7e6}}th{{background:#edf2f3}}.ok{{color:#167248}}.bad{{color:#a42b28}}img{{width:100%;height:auto}}.pair{{display:grid;grid-template-columns:3fr 2fr;gap:16px;align-items:center}}figure{{margin:0}}figcaption{{font-size:12px;color:#607780}}a{{color:#17697b}}section{{padding:10px 0 20px;border-bottom:1px solid #dce6e4}}pre{{white-space:pre-wrap;word-break:break-word;font-size:12px}}@media(max-width:650px){{main{{padding:20px}}.pair{{grid-template-columns:1fr}}}}@media print{{body{{background:white}}main{{margin:0;padding:0}}}}</style>
<main><p class='sub'>ASTERDOCK SPACE / WORMLAB {version} / OFFLINE ACCEPTANCE</p><h1>场景、锚点与交互验收：{status}</h1><p class='sub'>{e(report['generated_local'])}（香港时间）</p>
{scope_note}<div class='summary'>自动测试 {tests.get('passed',0)} / {tests.get('total',0)} 项通过；{sum(s['success'] for s in scenes)} / {len(scenes)} 个内置场景通过。<br>实际窗口中的拖拽、键盘、锚点编辑、场景保存和双视角录制：{'通过' if gui.get('success') else '未通过'}。</div>
<p><a href='../docs/0.3.6更新说明.md'>0.3.6 规划统计与平滑跟随说明</a> · <a href='../docs/0.3.2中心孔第一视角说明.md'>0.3.2 中心孔第一视角说明</a> · <a href='../docs/0.3操作手册.md'>操作手册</a> · <a href='../docs/0.3需求与验收.md'>需求与验收范围</a> · <a href='../docs/0.3技术说明.md'>技术说明</a> · <a href='acceptance_report.json'>机器可读完整报告</a></p>
{hud_section}{performance_section}{computation_section}{approach_section}<h2>九个内置场景分别验证</h2><table><tr><th>场景</th><th>结果</th><th>完整轮次 / 要求</th><th>支撑交换</th><th>绕障规划</th><th>最大到达误差</th></tr>{scenario_rows}</table><p class='sub'>地面、墙面与柱间场景连续完成两轮，不在两轮之间复位。九个场景均连续完成两轮；举牌每轮包含上墙、从地面拾取、翻转展示、放回与返程。每次交换支撑均对接到场景中已放置的锚点。</p>
<div class='limit'>本报告代表离线仿真。质量、限位和驱动参数尚未实物标定；锁紧机构按真机的扭矩夹紧流程建模，接触位置、刚度和摩擦是假设，锁住之后用理想固定约束承载，未验证真实夹持、滑移和承载。展示牌使用用户原图，为无载荷动力学的视觉道具。卫星巡检与模块更换未纳入本阶段。</div>
<h2>对接与毫米级微调第一视角</h2><p>A/B 两端均通过实际物理运动执行接近、±1mm 微调、对齐和锁定，逐帧检查三个锚点特征是否真正出现在渲染图像中。该结果验证仿真光路可行，不代表已完成真机相机标定。</p><img src='docking_camera/docking_contact_sheet.png' alt='A/B 对接与微调原始视角'><p><a href='docking_camera/verification.json'>对接视觉完整验证数据</a></p>{gallery}<h2>实际窗口交互检查</h2><img src='ui_acceptance.png' alt='WormLab {version} 实际窗口'><table><tr><th>交互项目</th><th>结果</th></tr>{gui_rows}</table>
<details><summary>查看 {tests.get('total',0)} 项自动测试明细</summary><table>{rows}</table></details><h2>数据与复验</h2><p>每个场景保留一轮完整任务的总览 RGB、活动末端 RGB、相机参数、七轴状态、命令、锚点编号与阶段。两路图像使用同一仿真状态和时间戳；支撑交换后第一视角随活动端切换。数据均标记 simulation。</p><p>双击 START.bat 打开新版；双击 CHECK.bat 重跑全部验收。报告任何一项未通过时，整体状态保持未通过。</p>
<details><summary>环境与依赖版本</summary><pre>{e(json.dumps(report.get('environment',{}),ensure_ascii=False,indent=2))}</pre></details></main></html>"""
    (ROOT/"outputs"/"acceptance_report.html").write_text(body,encoding="utf-8")


def run():
    out=ROOT/"outputs";out.mkdir(exist_ok=True)
    # Do not silently show an earlier successful report if the new run fails.
    generated=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=8)))
    report={"schema":"wormlab.acceptance/1","version":__version__,"success":False,"generated_local":generated.isoformat(),"environment":{"python":platform.python_version(),"platform":platform.platform(),"mujoco":mujoco.__version__,"numpy":np.__version__,"scipy":importlib.metadata.version("scipy"),"PySide6-Essentials":importlib.metadata.version("PySide6-Essentials"),"robot_config_sha256":RobotConfig().sha256}}
    report_path=out/"acceptance_report.json"
    def save():
        report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
        make_report(report)
    save()
    try:
        try:
            gpu=subprocess.run(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],capture_output=True,text=True,timeout=10)
            report["environment"]["gpu"]=gpu.stdout.strip()
        except (FileNotFoundError,subprocess.TimeoutExpired):
            report["environment"]["gpu"]="not queried"
        tests=subprocess.run([sys.executable,"-m","pytest","-q","--junitxml",str(out/"test_results.xml")],cwd=ROOT,capture_output=True,text=True,encoding="utf-8",env=child_environment(),timeout=180)
        (out/"test_output.txt").write_text(tests.stdout+tests.stderr,encoding="utf-8")
        xml=ET.parse(out/"test_results.xml")
        cases=[]
        for node in xml.iter("testcase"):
            cases.append({"name":node.attrib["name"],"success":node.find("failure") is None and node.find("error") is None and node.find("skipped") is None,"seconds":float(node.attrib.get("time",0))})
        report["tests"]={"total":len(cases),"passed":sum(c["success"] for c in cases),"returncode":tests.returncode,"cases":cases}
        if tests.returncode!=0:
            raise RuntimeError("自动测试失败，查看 outputs/test_output.txt")
        print(f"Tests: {len(cases)} passed",flush=True)
        report["benchmark"]=benchmark()
        print("Physics, IK benchmark, recording and rendering completed",flush=True)
        from .scenario_acceptance import run_scenarios
        report["scenarios"]=run_scenarios()
        from .docking_camera_acceptance import run as run_docking_camera
        report["docking_camera"]=run_docking_camera()
        check_interfaces(report)
        report['success']=acceptance_success(report)
        save()
        print("Acceptance:","PASS" if report["success"] else "FAIL",str(out/"acceptance_report.html"),flush=True)
        return 0 if report["success"] else 1
    except Exception as exc:
        report["error"]=str(exc);save();print("Acceptance failed:",exc,flush=True);return 1
