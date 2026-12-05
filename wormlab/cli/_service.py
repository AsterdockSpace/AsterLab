"""What the local services that stand a simulation up behind HTTP have in common.

Everything that touches the simulation runs on one thread: a controller is not made for two, and a view draws only on the thread it
was made on. A clock on a thread of its own asks that one for time to go by, some fifty times a second, and requests are answered
in between. Answers are JSON unless a service sends something else.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
import time
import traceback


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, body, kind, status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _reply(self, value, status=200):
        self._send(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def _sent(self):
        """What was posted, as the object it says."""
        sent = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8") or "{}")
        if not isinstance(sent, dict):
            raise ValueError("请求内容须为 JSON 对象")
        return sent

    def log_message(self, *_):
        pass


class Service:
    """The one thread a service does its work on, and the server and the clock stood up round it."""

    def __init__(self, name):
        self.name = name
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)

    def do(self, work):
        """Carry ``work`` out on the thread everything is done on, and hand back what it returns or raise what it raises."""
        return self._worker.submit(work).result()

    def stand(self, handler, tick, close, host="127.0.0.1", port=0):
        """Start answering with ``handler``, and the clock: ``tick(seconds)`` is called on the working thread with the time gone by on the wall since it was last called. Returns the server; its address is ``server.address``, and ``server.shutdown()`` ends it, calling ``close`` on the working thread."""
        stopped = threading.Event()

        def run():
            last, said = time.perf_counter(), None
            while not stopped.wait(.02):
                passed, last = time.perf_counter() - last, time.perf_counter()
                try:
                    self.do(lambda: tick(passed))
                except Exception:
                    # A step that fails must not end the clock unseen: it is said once, and the clock goes on, so that the service still answers and can be reset.
                    wrong = traceback.format_exc()
                    if wrong != said:
                        said = wrong
                        print(wrong, file=sys.stderr, flush=True)

        server = ThreadingHTTPServer((host, port), handler)
        server.daemon_threads = True
        server.address = f"http://{host}:{server.server_address[1]}"
        ends = server.shutdown

        def shutdown():
            stopped.set()
            ticking.join(2.)
            ends()
            server.server_close()
            # What was made on the working thread is let go of there.
            self.do(close)
            self._worker.shutdown(wait=True)

        server.shutdown = shutdown
        ticking = threading.Thread(target=run, daemon=True, name=self.name + "-clock")
        ticking.start()
        threading.Thread(target=server.serve_forever, daemon=True, name=self.name + "-serve").start()
        return server
