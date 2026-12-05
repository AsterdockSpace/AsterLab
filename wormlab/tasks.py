"""Tasks: a list of skills to carry out in order, and what to do when one fails.

A task is plain data, so it can be written by hand, edited in a list, kept in
a file, or put together from a sentence. Each step asks for one skill by name
with its parameters, and may say how many times to try it again and what to
do if it still fails::

    {"schema": "wormlab.task/1", "name": "取回展示牌",
     "steps": [
       {"skill": "walk", "params": {"to": "t3"}, "retries": 1},
       {"skill": "show_board",
        "on_failure": {"steps": [{"skill": "walk", "params": {"to": "t0"}}], "then": "stop"}}]}

``on_failure`` is carried out once the retries are used up. Its ``then`` says
what follows: "retry" the step once more, "skip" it and go on, or "stop" the
task (the default). A task is itself a skill, so a step may be another task.

``decompose`` stands in for the model that will turn a sentence into steps.
Like that model, all it can produce is requests for skills.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request

from .intent import Refused
from .skills import Call,Failed,Ready,SKIPPED,Skill,catalogue,make,skill

SCHEMA="wormlab.task/1"


def _step(step,place):
    if not isinstance(step,dict) or not isinstance(step.get("skill"),str):raise Refused(f"{place}须写明技能名称")
    unknown=set(step)-{"skill","params","retries","on_failure"}
    if unknown:raise Refused(f"{place}含无法识别的字段："+"、".join(sorted(unknown)))
    params=step.get("params") or {}
    # Built here to be checked, and again each time the step is carried out.
    made=make(step["skill"],params)
    if isinstance(made,Task):params=dict(made.args)
    plain={"skill":step["skill"],"params":params,"retries":step.get("retries",0)}
    failure=step.get("on_failure")
    if failure is not None:
        if not isinstance(failure,dict) or set(failure)-{"steps","then"}:raise Refused(f"{place}的 on_failure 须为 steps 与 then 两项")
        plain["on_failure"]={"steps":[_step(inner,f"{place}的处置第 {i+1} 步") for i,inner in enumerate(failure.get("steps",[]))],"then":failure.get("then","stop")}
    # The same checks the runner makes, made when the task is written rather than when it fails.
    Call(made,retries=plain["retries"],then=plain.get("on_failure",{}).get("then","stop"))
    return plain


#: The most rounds a task may be asked to go through its steps in one go.
REPEAT_MOST=20


def closing(c,began):
    """What of the robot's standing is not as it was when a round began: a round that is to be gone through again has to end as it began. Each a line saying what, wanted and found."""
    now=standing(c)
    titles={"support":"支撑端","anchor":"支撑锚点","tools":"作业部","prop_held":"握持展示牌的一端","object_held":"抓手内物体"}
    return [f"{titles[key]} 应为 {began[key]}，实为 {now[key]}" for key in titles if now[key]!=began[key]]


def standing(c):
    """What a round of a task has to leave as it found: which end supports and on which anchor, and what each end carries."""
    return {"support":c.support,"anchor":c.anchor_ids[c.support],"tools":dict(c.tools),"prop_held":c.prop_held,"object_held":dict(c.object_held)}


@skill
class Task(Skill):
    """Carry out a list of skills in order, once or for a number of rounds. Tried again after a failure, it goes on from the step that failed.

    Gone through more than once, each round has to end where it began, on the
    same end and anchor and carrying the same: if one does not, the next is not begun.
    """
    name="task";title="任务"
    needs="满足第一步的前置条件；多轮时每轮结束的支撑端、锚点与携带物同开始时";proves="各步骤均达到其成功判据，各轮均已走完"
    params={"name":"任务名称","steps":"步骤：每步一个技能请求，可带重试次数 retries 和失败处置 on_failure","repeat":f"整组步骤连续执行的轮数，1 到 {REPEAT_MOST}，缺省 1"}

    def __init__(self,**params):
        super().__init__(**params)
        steps=self.args.get("steps",[])
        if not isinstance(steps,(list,tuple)):raise Refused("任务的步骤须为列表")
        self.repeat=self.args.get("repeat",1)
        if isinstance(self.repeat,bool) or not isinstance(self.repeat,int) or not 1<=self.repeat<=REPEAT_MOST:raise Refused(f"循环轮数 repeat 须为 1 到 {REPEAT_MOST} 之间的整数")
        if self.repeat==1:self.args.pop("repeat",None)
        self.steps=[_step(step,f"第 {i+1} 步") for i,step in enumerate(steps)]
        self.args["steps"]=self.steps
        # The round and the step in hand, and how each finished step ended: done or skipped. How the robot stood when the first round began.
        self.cycle=0;self.index=0;self.outcomes=[];self.began=None

    def ready(self,c):
        if not self.steps:raise Refused("任务没有步骤")

    def run(self,c):
        if self.began is None:self.began=standing(c)
        while self.cycle<self.repeat:
            while self.index<len(self.steps):
                step=self.steps[self.index];failure=step.get("on_failure",{})
                yield Ready()
                result=yield Call(make(step["skill"],step["params"]),retries=step["retries"],
                                  recovery=Task(name="失败处置",steps=failure["steps"]) if failure.get("steps") else None,then=failure.get("then","stop"))
                self.outcomes.append({"step":self.index,**({"cycle":self.cycle} if self.repeat>1 else {}),"skill":step["skill"],"outcome":"skipped" if result is SKIPPED else "done"})
                self.index+=1
            if self.cycle+1<self.repeat:
                differs=closing(c,self.began)
                if differs:raise Failed(f"第 {self.cycle+1} 轮结束时的状态与开始时不同，不能接着执行第 {self.cycle+2} 轮："+"；".join(differs))
                c.event("task_cycle_completed",name=self.args.get("name",""),cycle=self.cycle,cycles=self.repeat)
                self.index=0
            self.cycle+=1
        # Done, the round in hand stays the last one, as the step in hand stays the last step.
        self.cycle=self.repeat-1;self.index=len(self.steps)
        return self.outcomes

    def describe(self):
        name=self.args.get("name") or "任务"
        return f"{name if len(name)<=12 else name[:12]+'…'} {min(self.index+1,len(self.steps))}/{len(self.steps)}"+(f" · 第 {self.cycle+1}/{self.repeat} 轮" if self.repeat>1 else "")

    def to_dict(self):
        return {"schema":SCHEMA,"name":self.args.get("name",""),"steps":self.steps,**({"repeat":self.repeat} if self.repeat>1 else {})}

    def save(self,path):
        Path(path).write_text(json.dumps(self.to_dict(),ensure_ascii=False,indent=2),encoding="utf-8")


def load_task(path):
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data,dict) or data.get("schema")!=SCHEMA:raise Refused("不是 "+SCHEMA+" 任务文件")
    unknown=set(data)-{"schema","name","steps","repeat"}
    if unknown:raise Refused("任务文件含无法识别的字段："+"、".join(sorted(unknown)))
    return Task(name=data.get("name",""),steps=data.get("steps",[]),repeat=data.get("repeat"))


_SPLIT=re.compile(r"[，,；;。\n]|然后|接着|之后|随后")


def _anchor(part,scene):
    """The anchor a phrase names, by its name or its number; the longest that fits."""
    squeezed=part.replace(" ","")
    found=[(len(text),station.id) for station in scene.anchors for text in (station.name.replace(" ",""),station.id) if text and text in squeezed]
    return max(found)[1] if found else None


def _holder(part,scene):
    """The tool holder a phrase names, by its name or its number."""
    squeezed=part.replace(" ","")
    found=[(len(text),holder["id"]) for holder in scene.holders for text in (holder["name"].replace(" ",""),holder["id"]) if text in squeezed]
    return max(found)[1] if found else None


def _thing(part,scene):
    """The object a phrase names, by its name or its number."""
    squeezed=part.replace(" ","")
    found=[(len(text),item["id"]) for item in scene.objects for text in (item["name"].replace(" ",""),item["id"]) if text in squeezed]
    return max(found)[1] if found else None


def _socket(part,scene):
    """The socket a phrase names, by its name or its number."""
    squeezed=part.replace(" ","")
    found=[(len(text),socket["id"]) for socket in scene.sockets for text in (socket["name"].replace(" ",""),socket["id"]) if text in squeezed]
    return max(found)[1] if found else None


def _wing(part,scene):
    """The solar wing a phrase names, by its name or its number."""
    squeezed=part.replace(" ","")
    found=[(len(text),wing["id"]) for wing in scene.wings for text in (wing["name"].replace(" ",""),wing["id"]) if text in squeezed]
    return max(found)[1] if found else None


def _inspection(part,scene):
    """The key module inspection point a phrase names, by its name or its id."""
    squeezed=part.replace(" ","")
    found=[(len(text),item) for item in scene.inspections for text in (item["name"].replace(" ",""),item["id"]) if text in squeezed]
    return max(found,key=lambda pair:pair[0])[1] if found else None


def decompose(text,scene):
    """Turn a sentence into requests for skills, by a few fixed rules.

    A placeholder for a language model, with the same output: a list of
    ``{"skill", "params"}``. Phrases are separated by commas or 然后.
    """
    from .templates import inspect_modules,standing_place_for_view
    requests=[]
    for part in (p.strip() for p in _SPLIT.split(text)):
        if not part:continue
        anchor=_anchor(part,scene);holder=_holder(part,scene);thing=_thing(part,scene);socket=_socket(part,scene);module=_inspection(part,scene)
        if holder and re.search(r"放回|放下|存|还",part):requests.append({"skill":"stow_tool","params":{"holder":holder}})
        elif holder and re.search(r"[取拿装]",part):requests.append({"skill":"take_tool","params":{"holder":holder}})
        elif _wing(part,scene) and re.search(r"辅助|帮|推",part):requests.append({"skill":"assist_wing","params":{"wing":_wing(part,scene)}})
        elif _wing(part,scene) and "展开" in part:requests.append({"skill":"deploy_wing","params":{"wing":_wing(part,scene)}})
        elif re.search(r"精修|校准|标定修正",part) and (socket or anchor):
            requests.append({"skill":"refine_target","params":{"socket":socket} if socket else {"anchor":anchor}})
        elif socket and "拔" in part:requests.append({"skill":"extract","params":{"socket":socket}})
        elif socket and "插" in part:requests.append({"skill":"insert","params":{"socket":socket}})
        elif thing and re.search(r"放回|放下|放到",part):requests.append({"skill":"place","params":{"object":thing}})
        elif thing and re.search(r"[抓拿取]",part):requests.append({"skill":"grasp","params":{"object":thing}})
        elif "回正" in part:requests.append({"skill":"restore_host","params":{}})
        elif "展示" in part:requests.append({"skill":"show_board","params":{}})
        elif re.search(r"[取拿抓]",part) and "牌" in part:requests.append({"skill":"take_board","params":{}})
        elif re.search(r"关键模块巡检|巡检探伤",part):requests.extend({"skill":s["skill"],"params":s["params"]} for s in inspect_modules(scene)["steps"])
        elif re.search(r"观察|查看|检查|探伤|看",part) and module:
            stand=standing_place_for_view(scene,module["point"],module["normal"],module.get("distance_m"))
            requests.append({"skill":"walk","params":{"to":stand}})
            requests.append({"skill":"observe","params":{"point":module["point"],"normal":module["normal"],"label":module["name"],**({"distance_m":module["distance_m"]} if "distance_m" in module else {})}})
        elif re.search(r"观察|查看|检查|看",part) and anchor:requests.append({"skill":"observe","params":{"target":anchor}})
        elif "对准" in part and anchor:requests.append({"skill":"aim_tool","params":{"target":anchor}})
        elif "对接" in part and anchor:requests.append({"skill":"dock","params":{"anchor":anchor}})
        elif re.search(r"走|前往|回到|去|到",part) and anchor:requests.append({"skill":"walk","params":{"to":anchor}})
        elif re.search(r"演示|走一圈|巡回",part):requests.append({"skill":"demonstrate","params":{}})
        else:raise Refused(f"无法识别该步骤：{part}")
    if not requests:raise Refused("没有可执行的步骤")
    return requests


def _scene_inventory(scene):
    return {
        "anchors": [{"id": a.id, "name": a.name, "surveyed": a.surveyed} for a in scene.anchors],
        "holders": [{"id": h["id"], "name": h.get("name", h["id"]), "tool": h["tool"]} for h in scene.holders],
        "objects": [{"id": o["id"], "name": o.get("name", o["id"]), "slot": o.get("slot"), "faulty": o.get("faulty", False)} for o in scene.objects],
        "slots": [{"id": s["id"], "name": s.get("name", s["id"])} for s in scene.slots],
        "sockets": [{"id": s["id"], "name": s.get("name", s["id"])} for s in scene.sockets],
        "wings": [{"id": w["id"], "name": w.get("name", w["id"])} for w in scene.wings],
    }


def vlm_decompose(text, scene, *, endpoint=None, model="qwen2.5-vl-7b", api_key=None, image_png_b64=None, timeout_s=10.):
    """Decompose an instruction into validated ``wormlab.task/1`` steps via a VLM endpoint, falling back to local rules when offline."""
    url = endpoint or os.environ.get("WORMLAB_VLM_URL")
    if not url:
        return decompose(text, scene)
    skills_spec = [{"skill": item["skill"], "params": item["params"]} for item in catalogue() if item["skill"] != "task"]
    prompt = (
        "你是空间在轨机器人的高层任务规划器。仅输出 JSON 对象 {\"steps\": [{\"skill\": ..., \"params\": {...}}]}，"  # i18n: keep  (sent to the model, never shown)
        "不得编造不存在的技能或场景编号。\n"
        f"可用技能：{json.dumps(skills_spec, ensure_ascii=False)}\n"
        f"当前场景对象：{json.dumps(_scene_inventory(scene), ensure_ascii=False)}\n"
        f"任务指令：{text}"
    )
    user_content = [{"type": "text", "text": prompt}]
    if image_png_b64:
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_png_b64}"}})
    payload = {
        "model": model,
        "temperature": 0.,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": user_content if image_png_b64 else prompt}],
    }
    headers = {"Content-Type": "application/json"}
    token = api_key or os.environ.get("WORMLAB_VLM_API_KEY")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url.rstrip("/"), data=json.dumps(payload).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as reply:
            body = json.loads(reply.read().decode("utf-8"))
        raw_content = body["choices"][0]["message"]["content"]
        # Strip optional markdown code fences if a local VLM wrapped the JSON.
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_content.strip())
        parsed = json.loads(cleaned)
        steps = parsed["steps"] if isinstance(parsed, dict) and "steps" in parsed else parsed
    except (urllib.error.URLError, OSError, KeyError, ValueError, TypeError) as failure:
        raise Refused(f"VLM 任务规划服务调用或解析失败：{failure}") from None
    if not isinstance(steps, list) or not steps:
        raise Refused("VLM 未返回非空技能列表")
    return [_step(step, f"VLM 第 {i + 1} 步") for i, step in enumerate(steps)]


def plan_task(controller, instruction_or_steps, *, name="自主规划任务", max_drift_deg=1.0, auto_stabilize=True, endpoint=None, image_png_b64=None):
    """L5 cognitive + physical planning entry: VLM/rule decomposition -> WorldModel physical check & momentum stabilization -> validated Task."""
    steps = (
        vlm_decompose(instruction_or_steps, controller.scene, endpoint=endpoint, image_png_b64=image_png_b64)
        if isinstance(instruction_or_steps, str)
        else [_step(s, f"第 {i + 1} 步") for i, s in enumerate(instruction_or_steps)]
    )
    stabilized, report = controller.preview_task(steps, max_drift_deg=max_drift_deg, auto_stabilize=auto_stabilize)
    if not report["feasible"]:
        reasons = "；".join(f"第 {item['step'] + 1} 步（{item['skill']}）{item['reason']}" for item in report["issues"])
        raise Refused(f"物理世界模型预演未通过：{reasons}")
    return Task(name=name, steps=stabilized), report
