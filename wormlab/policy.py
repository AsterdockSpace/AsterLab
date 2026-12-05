"""What passes between WormLab and a policy.

A policy is a Physical AI model that is shown what the robot senses inside the
local contact funnel and answers with what to do next. It runs in a process or
on a machine of its own, and WormLab has one client for all of them: changing
the model changes nothing here.

What it is shown is a packet (``wormlab.policy/3``): the task, the observation
with local 6D contact wrench and what the end camera reads off the target's
tag, the camera's RGB picture, and the recent proprioceptive lag history for
online physical adaptation (RMA). What it answers is a stretch of actions in
the free end's outward docking frame (``ee_delta_local``), whether a lock is
wanted closed, an optional lateral compliance scale, and whether it would
rather stand off: hold where it is, or back out of the mouth first.

The flight arm has no depth sensor and a packet carries no depth. A model
trained when it did (``wormlab.lerobot_export/2``) says so, and is sent the
simulation's depth beside the picture.

Nothing a policy answers is carried out as it stands. Each action becomes an
intent submitted to the controller, and passes the same checks as a request
from a hand or a planner. Remote HTTP queries can be issued asynchronously so
simulation physics and the UI advance without freezing while a model computes.

The server side of the wire is read in the training environment as well, so
this module needs nothing but NumPy and Pillow until a packet is made from a
controller.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import socket
import sys
import threading
import time
import urllib.parse
import uuid

import numpy as np
from PIL import Image

from .exporting import DEPTH_SCALE, FPS as ACTION_HZ, RMA_STEPS, crop_roi
from .intent import Refused

SCHEMA = "wormlab.policy/3"
#: What ``retract_or_hold`` of an action asks for: below the first, carry on; from it, stop and hold; from the second, first back straight out of the mouth by ``RETRACT_M``.
HOLD_ABOVE = .35
RETRACT_ABOVE = .75
RETRACT_M = .015
#: How long a policy has to go on asking to stand off, action after action, before it is taken at its word, s. What it asks is what it makes of the one
#: observation before it, and one reading lost is no reason to stop: it is whoever carries its actions out that remembers how long it has been asking.
STAND_OFF_AFTER_S = .8
#: The longest stretch of actions a policy may answer with, and the most one action may ask the end to move and turn.
MOST_ACTIONS = 100
MOST_MOVE_M = .05
MOST_TURN_RAD = .35
#: Allowed range for optional compliance stiffness modulation.
COMPLY_RANGE = (.2, 5.)
#: How long a policy is waited for, s.
PATIENCE_S = 10.
#: The header a client names itself by, and how many clients a server remembers at once.
SESSION_HEADER = "X-Wormlab-Session"
SESSIONS_KEPT = 32
#: Server listen backlog and the threshold above which a slow HTTP request is logged to stderr, s.
LISTEN_BACKLOG = 64
SLOW_REQUEST_S = 2.


def picture(image):
    """A camera RGB picture as it travels in a packet."""
    image = np.asarray(image, dtype=np.uint8)
    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format="PNG", compress_level=1)
    return {"png_base64": base64.b64encode(stream.getvalue()).decode("ascii"), "width": int(image.shape[1]), "height": int(image.shape[0])}


def unpack(sent):
    """The RGB picture of a packet as an array again."""
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(sent["png_base64"]))).convert("RGB"))


def depth_picture(depth_m):
    """A metric depth map (m) packed losslessly to 0.1 mm resolution in 16-bit PNG."""
    depth_m = np.asarray(depth_m, dtype=np.float32)
    u16 = np.clip(np.round(depth_m * DEPTH_SCALE), 0, 65535).astype(np.uint16)
    stream = io.BytesIO()
    Image.fromarray(u16).save(stream, format="PNG", compress_level=1)
    return {"png_base64": base64.b64encode(stream.getvalue()).decode("ascii"), "width": int(u16.shape[1]), "height": int(u16.shape[0]), "scale_m_per_unit": 1. / DEPTH_SCALE}


def unpack_depth(sent):
    """The metric depth map (float32, m) unpacked from a packet."""
    u16 = np.asarray(Image.open(io.BytesIO(base64.b64decode(sent["png_base64"]))), dtype=np.uint16)
    return u16.astype(np.float32) * float(sent.get("scale_m_per_unit", 1. / DEPTH_SCALE))


def packet(c, task, privileged=False, history=None, depth=False, earlier=None):
    """What a policy is shown at one instant: task, observation, the end camera's picture, RMA history, and optional privileged truth. ``depth`` adds the depth picture a model of the earlier format was trained on.

    ``earlier`` is the packet of the instant one action before, for a policy that looks at two (see :attr:`Policy.earlier`); its observation, picture and history go along.
    """
    from .kinematics import inverse
    from .observation import local_pose_delta
    seen = c.rgbd() if depth else c.picture()
    if seen is not None and len(seen) < 3:
        seen = (*seen, None)
    obs = c.snapshot()
    shown = {"schema": SCHEMA, "rate_hz": ACTION_HZ, "task": dict(task), "observation": obs, "images": {}, "history": [list(map(float, item)) for item in (history or ())][-RMA_STEPS:]}
    if seen is not None:
        rgb, cal, depth_m = seen
        # A model is fed the square at the centre of the picture and nothing else of it, so that is all that is sent; ``camera`` describes the whole picture it was cut from.
        shown["images"]["active_end"] = {**picture(crop_roi(rgb)), "camera": cal}
        if depth_m is not None:
            shown["images"]["active_end_depth"] = depth_picture(crop_roi(depth_m))
    if earlier is not None:
        shown["earlier"] = {key: earlier[key] for key in ("observation", "images", "history")}
    if privileged:
        if "target_socket" in task:
            socket_id = task["target_socket"]
            outlet = c.outlet(socket_id)
            mate, _ = c.insertion_pose(socket_id, float(outlet["depth_m"]) - .001, float(task.get("roll_deg", 0.)))
            axis_scene = -np.asarray(outlet["pose"], dtype=float)[:3, 2]
        else:
            station = c.scene.anchor(task["target_anchor"])
            mate = station.mate(c.free_end)
            axis_scene = station.pose[:3, 2]
        support = inverse(c.anchor)
        cmd_world = c.physics.kin.free_pose(c.backend.desired, c.support, c.anchor)
        actual_world = c.backend.tcp(c.free_end)
        shown["privileged"] = {
            "target_ee_support": (support @ mate).tolist(),
            "approach_axis_support": (support[:3, :3] @ axis_scene).tolist(),
            "target_in_command_local": local_pose_delta(cmd_world, mate, c.free_end).tolist(),
            "target_in_actual_local": local_pose_delta(actual_world, mate, c.free_end).tolist(),
            # Whether the tag can be read from here at all, were nothing in the way of the detector; None where no tag is looked for or nothing can say.
            "tag_in_view": None if (clear := c.fiducial(clear=True)) is None else bool(clear[6]),
        }
    return shown


def check_actions(answer):
    """The actions of a policy's answer, checked for form. Refused, with the reason, if they are not actions."""
    if not isinstance(answer, dict) or answer.get("schema") != SCHEMA:
        raise Refused("策略的回答不是 " + SCHEMA)
    actions = answer.get("actions")
    if not isinstance(actions, list) or not 1 <= len(actions) <= MOST_ACTIONS:
        raise Refused(f"策略须回答 1 到 {MOST_ACTIONS} 个动作")
    checked = []
    for index, action in enumerate(actions):
        if not isinstance(action, dict):
            raise Refused(f"第 {index} 个动作不是键值表")
        delta = action.get("ee_delta_local")
        wanted = action.get("clamp_wanted") or {}
        comply = action.get("comply_scale", 1.)
        stand_off = action.get("retract_or_hold", 0.)
        if delta is not None:
            delta = np.asarray(delta, dtype=float)
            if delta.shape != (6,) or not np.isfinite(delta).all():
                raise Refused(f"第 {index} 个动作的末端位姿增量须为六个有限数")
            if np.linalg.norm(delta[:3]) > MOST_MOVE_M or np.linalg.norm(delta[3:]) > MOST_TURN_RAD:
                raise Refused(f"第 {index} 个动作一步超过 {MOST_MOVE_M*1000:.0f} mm 或 {np.rad2deg(MOST_TURN_RAD):.0f}°")
        if not isinstance(wanted, dict) or set(wanted) - {"A", "B"} or not all(isinstance(value, bool) for value in wanted.values()):
            raise Refused(f"第 {index} 个动作的锁紧指令无效")
        if not isinstance(comply, (int, float)) or isinstance(comply, bool) or not np.isfinite(comply) or not COMPLY_RANGE[0] <= float(comply) <= COMPLY_RANGE[1]:
            raise Refused(f"第 {index} 个动作的柔顺倍率须在 {COMPLY_RANGE[0]} 到 {COMPLY_RANGE[1]} 之间")
        if not isinstance(stand_off, (int, float)) or isinstance(stand_off, bool) or not np.isfinite(stand_off) or not 0. <= float(stand_off) <= 1.:
            raise Refused(f"第 {index} 个动作的驻留回撤请求须在 0 到 1 之间")
        checked.append({"ee_delta_local": delta, "clamp_wanted": dict(wanted), "comply_scale": float(comply), "retract_or_hold": float(stand_off)})
    return checked


class Policy:
    """A policy as WormLab sees one: it is told the task, then shown packets and answers each with actions."""
    name = "policy"
    remote = False
    #: Whether it needs the depth picture of the earlier format beside the camera's.
    depth = False
    #: Whether it also looks at the instant one action before the one it is asked about, as a model trained on two frames in a row does.
    #: Its packets then carry that instant as ``earlier`` where there was one; where there was not (the first question, or one put after
    #: actions were refused and the robot stood), the policy takes the instant it is shown for both.
    earlier = False
    #: Whether a reply starts from the moment it was asked for, as a model's does from what it is shown; a policy that plays something back goes on
    #: from where its last reply ended instead. The robot asks for the next reply while it does the last action of the one before, and of a reply that
    #: starts from the moment of asking, leaves out what is for the ticks since.
    from_asking = True

    def reset(self, task):
        """A new attempt begins."""

    def act(self, shown):
        """The actions to take from here: a list of {"ee_delta_local": six numbers or None, "clamp_wanted": {end: bool}, "comply_scale": float, "retract_or_hold": 0 to 1}; the last two may be left out."""
        raise NotImplementedError

    def suspend(self):
        """Hand over what is remembered of the attempt under way, and forget it: a server keeps it while it answers someone else."""
        return None

    def resume(self, state):
        """Take up an attempt again from what ``suspend`` handed over, or a fresh one from ``None``."""

    def close(self):
        """Release any transport or worker resources held by this policy client."""

    def answer(self, shown):
        """What goes back over the wire for one packet."""
        return {
            "schema": SCHEMA,
            "policy": self.name,
            "actions": [
                {
                    "ee_delta_local": None if action.get("ee_delta_local") is None else np.asarray(action["ee_delta_local"], dtype=float).tolist(),
                    "clamp_wanted": dict(action.get("clamp_wanted") or {}),
                    "comply_scale": float(action.get("comply_scale", 1.)),
                    "retract_or_hold": float(action.get("retract_or_hold", 0.)),
                }
                for action in self.act(shown)
            ],
        }

    def ask_async(self, shown) -> Future:
        """Issue a query. In-process policies resolve immediately; remote HTTP policies run on a worker thread."""
        done = Future()
        try:
            done.set_result(self.answer(shown))
        except Exception as exc:
            done.set_exception(exc)
        return done


class RemotePolicy(Policy):
    """A policy in a process of its own, spoken to over HTTP without blocking simulation or UI."""
    remote = True

    def __init__(self, address):
        self.address = address.rstrip("/")
        parsed = urllib.parse.urlsplit(self.address)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise Refused("策略须写成 local:<名称> 或策略服务的地址")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port
        self._base_path = parsed.path.rstrip("/")
        # Who is asking: a server answering several clients keeps what it remembers of each attempt apart by this.
        self.session = uuid.uuid4().hex
        self._conn = None
        self._conn_lock = threading.Lock()
        self.last_wire_s = 0.
        self.last_reconnected = False
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wormlab-policy")
        told = self._ask("/info")
        self.name = str(told.get("policy", "remote"))
        self.from_asking = bool(told.get("from_asking", True))

    def _open_conn(self):
        cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
        conn = cls(self._host, self._port, timeout=PATIENCE_S)
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        return conn

    def _close_conn(self):
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    def close(self):
        with self._conn_lock:
            self._close_conn()
        self._pool.shutdown(wait=False)

    def _ask(self, path, sent=None):
        started = time.perf_counter()
        conn_s = 0.
        method = "GET" if sent is None else "POST"
        body = None if sent is None else json.dumps(sent).encode("utf-8")
        headers = {SESSION_HEADER: self.session, "Connection": "keep-alive"}
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        with self._conn_lock:
            for attempt in range(2):
                reused = self._conn is not None
                try:
                    if reused:
                        conn = self._conn
                    else:
                        t_conn = time.perf_counter()
                        conn = self._open_conn()
                        conn_s += time.perf_counter() - t_conn
                    self._conn = conn
                    conn.request(method, (self._base_path + path) or "/", body=body, headers=headers)
                    reply = conn.getresponse()
                    raw = reply.read()
                    if reply.will_close:
                        self._close_conn()
                    if reply.status >= 400:
                        raise Refused(f"策略服务 {self.address} 没有应答：HTTP {reply.status} {reply.reason}")
                    decoded = json.loads(raw.decode("utf-8"))
                    wire_s = time.perf_counter() - started
                    self.last_wire_s = wire_s
                    self.last_reconnected = bool(attempt > 0)
                    if wire_s >= SLOW_REQUEST_S:
                        print(
                            f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] SLOW_CLIENT {path} "
                            f"session={self.session[:8]} wire={wire_s * 1000.:.1f}ms "
                            f"(connect={conn_s * 1000.:.1f}ms, attempt={attempt + 1})",
                            file=sys.stderr,
                            flush=True,
                        )
                    return decoded
                except Refused:
                    raise
                except TimeoutError as timed_out:
                    self._close_conn()
                    raise Refused(f"策略服务 {self.address} 没有应答：{timed_out}") from None
                except (http.client.HTTPException, OSError) as lost:
                    self._close_conn()
                    if reused and attempt == 0:
                        continue
                    raise Refused(f"策略服务 {self.address} 没有应答：{lost}") from None
                except ValueError as failure:
                    self._close_conn()
                    raise Refused(f"策略服务 {self.address} 没有应答：{failure}") from None

    def reset(self, task):
        said = self._ask("/reset", {"schema": SCHEMA, "task": dict(task)}) or {}
        self.depth, self.earlier = bool(said.get("depth", False)), bool(said.get("earlier", False))

    def answer(self, shown):
        return self._ask("/act", shown)

    def ask_async(self, shown) -> Future:
        return self._pool.submit(self.answer, shown)


#: Policies in this process, by name: stand-ins and tests.
LOCAL = {}


def local(name):
    """Enter a way of making a policy in this process under a name."""
    def enter(make):
        LOCAL[name] = make
        return make
    return enter


def connect(where):
    """A policy from where it is said to be: ``local:<name>`` in this process, or the address of a policy server."""
    if not isinstance(where, str):
        raise Refused("策略须写成 local:<名称> 或策略服务的地址")
    if where.startswith("local:"):
        from . import policies  # the stand-ins enter themselves on import
        name = where[6:]
        if name not in LOCAL:
            raise Refused("没有这个本地策略：" + name)
        return LOCAL[name]()
    if where.startswith(("http://", "https://")):
        return RemotePolicy(where)
    raise Refused("策略须写成 local:<名称> 或策略服务的地址")


def serve(policy, host="127.0.0.1", port=0):
    """Stand a policy up as a server, in a thread of this process. Returns the server; its address is ``server.address``, and ``server.shutdown()`` ends it.

    Requests arrive on a thread each, but the policy answers them one at a time on a single thread of its own: a model is
    not asked two things at once, and its inference stays on one thread. Clients that name themselves are kept apart, each
    with what the policy remembers of its attempt; unnamed requests share one.
    """
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wormlab-policy-serve")
    kept, active = OrderedDict(), [None]
    stopped = threading.Event()
    conns_lock = threading.Lock()
    open_conns = set()

    def turn_to(session):
        if session == active[0]:
            return
        kept[active[0]] = policy.suspend()
        while len(kept) > SESSIONS_KEPT:
            kept.popitem(last=False)
        policy.resume(kept.pop(session, None))
        active[0] = session

    def reset(session, task):
        t0 = time.perf_counter()
        turn_to(session)
        policy.reset(task)
        return {"schema": SCHEMA, "policy": policy.name, "depth": bool(policy.depth), "earlier": bool(policy.earlier)}, t0, time.perf_counter()

    def act(session, sent):
        t0 = time.perf_counter()
        turn_to(session)
        return policy.answer(sent), t0, time.perf_counter()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30.

        def setup(self):
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            with conns_lock:
                open_conns.add(self.connection)

        def handle_one_request(self):
            try:
                super().handle_one_request()
            except (ConnectionError, OSError):
                self.close_connection = True

        def finish(self):
            with conns_lock:
                open_conns.discard(self.connection)
            try:
                super().finish()
            except OSError:
                pass

        def _reply(self, value, status=200):
            body = json.dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if stopped.is_set():
                self.close_connection = True
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_GET(self):
            if stopped.is_set():
                self.close_connection = True
                return
            if self.path == "/info":
                self._reply({"schema": SCHEMA, "policy": policy.name, "rate_hz": ACTION_HZ, "depth": bool(policy.depth), "earlier": bool(policy.earlier), "from_asking": bool(getattr(policy, "from_asking", True))})
            else:
                self._reply({"error": "unknown"}, 404)

        def do_POST(self):
            if stopped.is_set():
                self.close_connection = True
                return
            arrived = time.perf_counter()
            session = self.headers.get(SESSION_HEADER)
            try:
                sent = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
                body_done = time.perf_counter()
                if sent.get("schema") != SCHEMA:
                    raise ValueError("not " + SCHEMA)
                if self.path == "/reset":
                    payload, started, ended = worker.submit(reset, session, sent["task"]).result()
                elif self.path == "/act":
                    payload, started, ended = worker.submit(act, session, sent).result()
                else:
                    self._reply({"error": "unknown"}, 404)
                    return
                write_started = time.perf_counter()
                self._reply(payload)
                now = time.perf_counter()
                total_s = now - arrived
                if total_s >= SLOW_REQUEST_S:
                    rd_ms = (body_done - arrived) * 1000.
                    q_ms = max(0., (started - body_done) * 1000.)
                    ex_ms = (ended - started) * 1000.
                    wr_ms = (now - write_started) * 1000.
                    print(
                        f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] SLOW {self.path} "
                        f"session={(session or '-')[:8]} total={total_s * 1000.:.1f}ms "
                        f"(read={rd_ms:.1f}ms, queue={q_ms:.1f}ms, exec={ex_ms:.1f}ms, write={wr_ms:.1f}ms)",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception as failure:
                print(
                    f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] ERROR {self.path} "
                    f"session={(session or '-')[:8]}: {failure}",
                    file=sys.stderr,
                    flush=True,
                )
                try:
                    self._reply({"error": str(failure)}, 400)
                except OSError:
                    self.close_connection = True

        def log_message(self, *_):
            pass

    class Server(ThreadingHTTPServer):
        request_queue_size = LISTEN_BACKLOG
        daemon_threads = True

        def handle_error(self, request, client_address):
            if stopped.is_set():
                return
            exc = sys.exc_info()[1]
            if isinstance(exc, (ConnectionError, OSError)):
                return
            super().handle_error(request, client_address)

        def open_connection_count(self) -> int:
            with conns_lock:
                return len(open_conns)

        def shutdown(self):
            stopped.set()
            with conns_lock:
                conns = list(open_conns)
                open_conns.clear()
            for sock in conns:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
            super().shutdown()
            worker.shutdown(wait=False)

    server = Server((host, port), Handler)
    server.address = f"http://{server.server_address[0]}:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
