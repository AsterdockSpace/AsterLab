from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

import numpy as np
from PIL import Image

from .config import ROOT, RobotConfig
from .exporting import ROI_SIZE, crop_roi, encode_depth_rgb
from .observation import ACTION_HZ, EPISODE_SCHEMA, SCHEMA, action

#: Depth PNG quantization: 10000 counts per metre (0.1 mm resolution, up to 6.5535 m in uint16).
DEPTH_SCALE = 10000.
COMPATIBLE_EPISODE_SCHEMAS = ("wormlab.episode/3", EPISODE_SCHEMA)


def pack_depth_u16(depth_m):
    return np.clip(np.round(np.asarray(depth_m, dtype=np.float32) * DEPTH_SCALE), 0, 65535).astype(np.uint16)


def whole(path,write):
    """Write a file so that under its name it is either all there or not there: written beside itself first, then put in place in one move. A recording cut short leaves no half a picture to be taken for a whole one."""
    part=path.with_name(path.name+".part")
    try:write(part)
    except BaseException:
        part.unlink(missing_ok=True);raise
    os.replace(part,path)


class Recorder:
    """Each frame and observation share one state and timestamp.

    A sample is written once the next one has come, because its action is what
    was commanded by then. The last sample of an episode has no action.
    """
    def __init__(self, config: RobotConfig, task="末端对接与换支撑", output=None, *, replace=False, compress_level=6, operator=None, compact_vision=False, pod=None):
        stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path=Path(output) if output else ROOT/"outputs"/"episodes"/(stamp+"_"+uuid.uuid4().hex[:6])
        # Checks that run again and again keep one episode each: the new run replaces the last. It is recorded beside the last
        # and takes its place only when it is closed, so a run that dies half way leaves the last one as it was.
        self._final=None
        if output and replace and self.path.exists():
            self._final=self.path;self.path=self.path.with_name(self.path.name+".recording")
            if self.path.exists():shutil.rmtree(self.path)
        self.path.mkdir(parents=True,exist_ok=False)
        (self.path/"frames").mkdir()
        (self.path/"first_person").mkdir()
        self.config=config
        self.compress_level = compress_level
        self.compact_vision = bool(compact_vision)
        units = {
            "position": "m",
            "angle": "rad",
            "torque": "Nm",
            "force": "N",
            "time": "s",
            "depth_png_m_per_unit": None if self.compact_vision else 1. / DEPTH_SCALE,
            "depth_encoding": "multiscale_rgb_400_120_40mm" if self.compact_vision else "uint16_0.1mm",
        }
        self.metadata={"schema":EPISODE_SCHEMA,"observation_schema":SCHEMA,"source":"simulation","created_utc":datetime.now(timezone.utc).isoformat(),"task":task,"operator":operator,"robot_config_sha256":config.sha256,"calibration_status":config["calibration_status"],"calibration_version":config["calibration_status"],"units":units,"camera":"MuJoCo rendered streams; not physical cameras","camera_streams":[],"assumptions":config["assumptions"],
                       "action":{"rate_hz":ACTION_HZ,"main":"ee_delta_local","support_frame":"ee_delta_support","beside":"q_target_rad","discrete":["clamp_wanted","attached","support","retract_or_hold"],"meaning":"the action of a sample is what was commanded by the time of the next sample; the last sample has none"},"status":"recording"}
        if self.compact_vision:
            self.metadata["roi_size"] = ROI_SIZE
        # The collection pod the episode was recorded in, where it was recorded in one: a set is divided by it.
        if pod is not None:self.metadata["pod_id"]=str(pod)
        (self.path/"robot_config.json").write_text(json.dumps(config.raw,ensure_ascii=False,indent=2),encoding="utf-8")
        self._write_metadata()
        self.file=(self.path/"observations.jsonl").open("w",encoding="utf-8")
        self.count=0
        self.last_time=None
        self.closed=False
        self._pending=None

    def _write_metadata(self):
        whole(self.path/"metadata.json",lambda part:part.write_text(json.dumps(self.metadata,ensure_ascii=False,indent=2),encoding="utf-8"))

    def _picture(self,name,pixels):
        whole(self.path/name,lambda part:Image.fromarray(pixels).save(part,format="PNG",compress_level=self.compress_level))

    def capture(self,snapshot,image=None,camera=None,first_person_image=None,first_person_camera=None,first_person_depth=None,*,image_time_s=None,first_person_time_s=None):
        if self.closed:
            raise ValueError("录制已结束")
        row=dict(snapshot)
        t=float(row["sim_time_s"])
        if self.last_time is not None and t<=self.last_time:
            raise ValueError("采样时间必须严格递增；复位仿真前应结束当前片段")
        self.last_time=t
        if self.count==0:self.metadata["source"]=row["source"]
        # Every stream carries its own time and says whether it is a repeat. In simulation they all share one instant.
        row["streams"]={"state":{"t_s":t,"stale":bool(row["stale"])}}
        if image is not None:row["streams"]["overview"]={"t_s":t if image_time_s is None else float(image_time_s),"stale":False}
        if first_person_image is not None:row["streams"]["active_end"]={"t_s":t if first_person_time_s is None else float(first_person_time_s),"stale":False}
        if first_person_depth is not None:row["streams"]["active_end_depth"]={"t_s":t if first_person_time_s is None else float(first_person_time_s),"stale":False}
        row["sample_index"]=self.count
        row["image_path"]=None
        row["first_person_image_path"]=None
        row["first_person_depth_path"]=None
        if image is not None:
            name=f"frames/{self.count:06d}.png"
            self._picture(name,np.asarray(image,dtype=np.uint8))
            row["image_path"]=name
            row["camera"]=camera
            if "overview" not in self.metadata["camera_streams"]:self.metadata["camera_streams"].insert(0,"overview")
        if first_person_image is not None:
            name=f"first_person/{self.count:06d}.png"
            eye_rgb = np.asarray(first_person_image, dtype=np.uint8)
            if self.compact_vision:
                eye_rgb = crop_roi(eye_rgb, ROI_SIZE)
            self._picture(name,eye_rgb)
            row["first_person_image_path"]=name
            row["first_person_camera"]=first_person_camera
            if first_person_camera and first_person_camera.get("render_policy")=="raw_unmasked":
                self.metadata["first_person_policy"]="raw_unmasked"
            if "active_end" not in self.metadata["camera_streams"]:self.metadata["camera_streams"].append("active_end")
        if first_person_depth is not None:
            (self.path/"first_person_depth").mkdir(exist_ok=True)
            name=f"first_person_depth/{self.count:06d}.png"
            depth_img = encode_depth_rgb(first_person_depth, ROI_SIZE) if self.compact_vision else pack_depth_u16(first_person_depth)
            self._picture(name,depth_img)
            row["first_person_depth_path"]=name
            if "active_end_depth" not in self.metadata["camera_streams"]:self.metadata["camera_streams"].append("active_end_depth")
        if self._pending is not None:self._write({**self._pending,"action":action(self._pending,row)})
        self._pending=row
        self.count+=1

    def _write(self,row):
        self.file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
        self.file.flush()

    def close(self,events=(),outcome="unlabelled"):
        if self.closed:
            return self.path
        if self._pending is not None:self._write({**self._pending,"action":None});self._pending=None
        self.file.close()
        whole(self.path/"events.json",lambda part:part.write_text(json.dumps(list(events),ensure_ascii=False,indent=2),encoding="utf-8"))
        self.metadata.update(status="complete",samples=self.count,outcome=outcome,observation_sha256=hashlib.sha256((self.path/"observations.jsonl").read_bytes()).hexdigest())
        self._write_metadata()
        self.closed=True
        if self._final is not None:
            shutil.rmtree(self._final);os.replace(self.path,self._final);self.path=self._final
        return self.path

    def abandon(self):
        """Throw away what was recorded: nothing is left of it, and an episode it was to take the place of stays as it was."""
        if self.closed:return
        self._pending=None;self.file.close();self.closed=True
        shutil.rmtree(self.path,ignore_errors=True)


class WindowRecorder:
    """Write complete synchronized samples on a bounded FIFO queue."""

    def __init__(self, config, task, output=None, *, replace=False, operator=None):
        self.recorder = Recorder(config, task=task, output=output, replace=replace, compress_level=1, operator=operator)
        self.path = self.recorder.path
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wormlab-record")
        self.writes = deque()
        self.skipped = 0

    @property
    def count(self):
        return self.recorder.count

    def capture(self, *sample):
        while self.writes and self.writes[0].done():
            self.writes[0].result()
            self.writes.popleft()
        if len(self.writes) >= 4:
            self.skipped += 1
            return
        self.writes.append(self.executor.submit(self.recorder.capture, *sample))

    def finish(self, events, outcome="unlabelled"):
        """Close the episode once what is queued is written. ``outcome`` says how what was recorded ended: "success", "failure", or "unlabelled" where nobody has said."""
        def finalize():
            try:
                for write in self.writes:
                    write.result()
                self.recorder.metadata["skipped_samples"] = self.skipped
                path = self.recorder.close(events, outcome)
                validation = validate_episode(path)
                if validation["success"]:
                    export_npz(path)
                return path, validation, self.skipped
            except Exception:
                self.recorder.file.close()
                raise

        future = self.executor.submit(finalize)
        self.executor.shutdown(wait=False)
        return future


def validate_episode(path):
    path=Path(path)
    metadata=json.loads((path/"metadata.json").read_text(encoding="utf-8"))
    rows=[json.loads(line) for line in (path/"observations.jsonl").read_text(encoding="utf-8").splitlines()]
    errors=[]
    if metadata.get("status")!="complete":
        errors.append("片段没有正常结束")
    if len(rows)<2:
        errors.append("少于两个样本")
    if metadata.get("observation_sha256")!=hashlib.sha256((path/"observations.jsonl").read_bytes()).hexdigest():
        errors.append("观察数据校验值不一致")
    last=-float("inf")
    images=0;first_person_images=0;valid_first_person_images=0;occluded_first_person_images=0
    geometry_warning_images=0;raw_first_person_images=0;replaced_first_person_images=0
    for i,row in enumerate(rows):
        if row["sim_time_s"]<=last:
            errors.append(f"样本 {i} 时间不递增")
        last=row["sim_time_s"]
        for key in ("q_rad","qd_rad_s","command_q_rad","command_qd_rad_s"):
            a=np.asarray(row[key],dtype=float)
            if a.shape!=(7,) or not np.isfinite(a).all():
                errors.append(f"样本 {i} 的 {key} 无效")
        if not any(row["attached"].values()):
            errors.append(f"样本 {i} 没有支撑端")
        if metadata.get("schema") in COMPATIBLE_EPISODE_SCHEMAS:
            taken=row.get("action")
            if "state" not in row.get("streams",{}) or not isinstance(row.get("takeover"),bool):
                errors.append(f"样本 {i} 缺少数据流时间戳或接管标记")
            locks=row.get("clamp",{})
            if set(locks)!={"A","B"} or not all(np.isfinite([lock["angle_rad"],lock["torque_nm"]]).all() for lock in locks.values()):
                errors.append(f"样本 {i} 的锁紧轴状态无效")
            if i==len(rows)-1:
                if taken is not None:errors.append("最后一个样本不应有动作")
            elif not isinstance(taken,dict) or np.asarray(taken.get("q_target_rad"),dtype=float).shape!=(7,) or not np.isfinite(np.asarray(taken["q_target_rad"],dtype=float)).all():
                errors.append(f"样本 {i} 的动作无效")
            elif taken["ee_delta_support"] is not None and (np.asarray(taken["ee_delta_support"],dtype=float).shape!=(6,) or not np.isfinite(np.asarray(taken["ee_delta_support"],dtype=float)).all()):
                errors.append(f"样本 {i} 的末端位姿增量无效")
            elif metadata.get("schema")==EPISODE_SCHEMA and taken.get("ee_delta_local") is not None and (np.asarray(taken["ee_delta_local"],dtype=float).shape!=(6,) or not np.isfinite(np.asarray(taken["ee_delta_local"],dtype=float)).all()):
                errors.append(f"样本 {i} 的末端对接系位姿增量无效")
        if row.get("first_person_depth_path"):
            depth_path=(path/row["first_person_depth_path"]).resolve()
            if not depth_path.is_relative_to(path.resolve()) or not depth_path.is_file():
                errors.append(f"样本 {i} 深度图缺失或路径越界")
            else:
                with Image.open(depth_path) as dimg:dimg.verify()
        elif "active_end_depth" in metadata.get("camera_streams",[]):
            errors.append(f"样本 {i} 缺少已声明的第一视角深度流")
        if row.get("image_path"):
            image_path=(path/row["image_path"]).resolve()
            if not image_path.is_relative_to(path.resolve()) or not image_path.is_file():
                errors.append(f"样本 {i} 图像缺失或路径越界")
            else:
                with Image.open(image_path) as image:
                    image.verify()
                images+=1
        if row.get("first_person_image_path"):
            eye_path=(path/row["first_person_image_path"]).resolve()
            if not eye_path.is_relative_to(path.resolve()) or not eye_path.is_file():
                errors.append(f"样本 {i} 第一视角图像缺失或路径越界")
            else:
                with Image.open(eye_path) as image:image.verify()
                first_person_images+=1
                calibration=row.get("first_person_camera",{})
                geometry_warning_images+=bool(calibration.get("geometry_overlap",False))
                replaced_first_person_images+=bool(calibration.get("image_replaced",False))
                if calibration.get("render_policy")=="raw_unmasked":
                    raw_first_person_images+=1
                    if not calibration.get("frame_valid",True) or calibration.get("image_replaced",False):errors.append(f"样本 {i} 声明原始第一视角但画面被替换或失效")
                if calibration.get("active_end")!=row["free_end"]:
                    errors.append(f"样本 {i} 第一视角与活动末端不一致")
                if calibration.get("frame_valid",True):valid_first_person_images+=1
                else:
                    occluded_first_person_images+=1
                    if not calibration.get("reason") or calibration.get("visibility")!="occluded":
                        errors.append(f"样本 {i} 第一视角无效但缺少遮挡说明")
        elif "active_end" in metadata.get("camera_streams",[]):
            errors.append(f"样本 {i} 缺少已声明的第一视角流")
    return {"success":not errors,"samples":len(rows),"images":images,"first_person_images":first_person_images,"valid_first_person_images":valid_first_person_images,"occluded_first_person_images":occluded_first_person_images,"geometry_warning_images":geometry_warning_images,"raw_first_person_images":raw_first_person_images,"replaced_first_person_images":replaced_first_person_images,"errors":errors,"source":metadata["source"]}


def export_npz(path):
    path=Path(path)
    validation=validate_episode(path)
    if not validation["success"]:
        raise ValueError("片段校验失败："+"；".join(validation["errors"]))
    rows=[json.loads(line) for line in (path/"observations.jsonl").read_text(encoding="utf-8").splitlines()]
    # Retain all timestamps. Do not synthesize higher-frequency observations.
    out=path/"dataset.npz"
    # Joint rotation, arm sweep and arm momentum, for the move in progress and since reset.
    # Only what every row of the episode carries: older episodes have fewer or none.
    names=sorted(set.intersection(*(set(r.get("motion",())) for r in rows)))
    motion={name:np.asarray([r["motion"][name] for r in rows]) for name in names}
    # What the robot stood on and under what gravity, and how the host moved.
    if all("host" in r and "environment" in r for r in rows):
        motion.update({"host_"+name:np.asarray([r["host"][name] for r in rows]) for name in rows[0]["host"]})
        motion.update({"environment_"+name:np.asarray([r["environment"][name] for r in rows]) for name in rows[0]["environment"]})
        motion["velocity_limit_rad_s"]=np.asarray([r["velocity_limit_rad_s"] for r in rows])
    if all("action" in r for r in rows):
        # The last sample has no action, and a change of support no pose change: those are NaN, and marked.
        taken=[r["action"] for r in rows];blank=[np.nan]*6
        motion.update(action_q_target_rad=np.asarray([a["q_target_rad"] if a else [np.nan]*7 for a in taken],dtype=float),
                      action_ee_delta_support=np.asarray([a["ee_delta_support"] if a and a["ee_delta_support"] is not None else blank for a in taken],dtype=float),
                      action_ee_delta_local=np.asarray([a.get("ee_delta_local") if a and a.get("ee_delta_local") is not None else blank for a in taken],dtype=float),
                      action_valid=np.asarray([a is not None for a in taken]),action_ee_valid=np.asarray([bool(a) and a["ee_delta_support"] is not None for a in taken]),
                      action_support=np.asarray([a["support"] if a else "" for a in taken]),action_clamp_wanted=np.asarray([[a["clamp_wanted"]["A"],a["clamp_wanted"]["B"]] if a else [False,False] for a in taken]),
                      clamp_angle_rad=np.asarray([[r["clamp"][e]["angle_rad"] for e in "AB"] for r in rows]),clamp_torque_nm=np.asarray([[r["clamp"][e]["torque_nm"] for e in "AB"] for r in rows]),clamp_state=np.asarray([[r["clamp"][e]["state"] for e in "AB"] for r in rows]),action_attached=np.asarray([[a["attached"]["A"],a["attached"]["B"]] if a else [False,False] for a in taken]),
                      ee_wrench_local=np.asarray([[r.get("ee_wrench_local",{}).get(e) or blank for e in "AB"] for r in rows],dtype=float),
                      first_person_depth_path=np.asarray([r.get("first_person_depth_path") or "" for r in rows]),
                      stale=np.asarray([r["stale"] for r in rows]),takeover=np.asarray([r["takeover"] for r in rows]),intent_source=np.asarray([r["intent_source"] or "" for r in rows]))
    np.savez_compressed(out,**motion,time_s=[r["sim_time_s"] for r in rows],q_rad=[r["q_rad"] for r in rows],qd_rad_s=[r["qd_rad_s"] for r in rows],command_q_rad=[r["command_q_rad"] for r in rows],command_qd_rad_s=[r["command_qd_rad_s"] for r in rows],support=[r["support"] for r in rows],phase=[r["phase"] for r in rows],image_path=[r["image_path"] or "" for r in rows],first_person_image_path=[r.get("first_person_image_path") or "" for r in rows],first_person_valid=[bool(r.get("first_person_image_path")) and r.get("first_person_camera",{}).get("frame_valid",True) for r in rows],first_person_invalid_reason=[r.get("first_person_camera",{}).get("reason","") if not r.get("first_person_camera",{}).get("frame_valid",True) else "" for r in rows],first_person_geometry_overlap=[r.get("first_person_camera",{}).get("geometry_overlap",False) for r in rows],first_person_image_replaced=[r.get("first_person_camera",{}).get("image_replaced",False) for r in rows],active_end=[r["free_end"] for r in rows],source=np.array(json.loads((path/"metadata.json").read_text(encoding="utf-8"))["source"]))
    return out
