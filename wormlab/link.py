"""What stands between a robot in orbit and the people on the ground.

On the bench a command reaches the controller at once and its state comes back
at once. In orbit neither does. A message takes its time to cross, and not
always the same time. The channel down is narrow, so a large message is a long
while in sending. And for most of an orbit, or most of a lunar day, there is no
contact at all: nothing can be sent up, and what the robot has to say waits on
board until the next pass.

``LinkEmulator`` puts those between whatever sends and whatever receives.
It carries bytes and knows nothing of what they mean; it does not touch the
controller, whose own loops run as before. It keeps no clock: every call says
what time it is, so a simulation run faster than the clock, or a test, sees the
same link as a rehearsal in real time. The same seed gives the same link.

What waits on board is sent in order of its priority: an alarm before the
state, the newest state before a snapshot, what is left of the past last.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import heapq

import numpy as np

from .intent import Refused

#: The order in which what waits on board is sent down.
ALARM, STATE, SNAPSHOT, HISTORY = range(4)


@dataclass(frozen=True)
class Link:
    """One kind of link: how long a message takes each way (s) and how much that varies, how long contact lasts and how long the gap
    between two contacts (s, no gap meaning contact without end), how fast the channel down carries (bit/s, None meaning no limit),
    and the share of messages lost on the way."""
    name: str
    about: str
    up_s: float = 0.
    up_jitter_s: float = 0.
    down_s: float = 0.
    down_jitter_s: float = 0.
    contact_s: float = 0.
    gap_s: float = 0.
    down_bps: float | None = None
    loss: float = 0.


PRESETS = {link.name: link for link in (
    Link("LOCAL_BENCH", "地面直连"),
    Link("LEO_DIRECT", "低轨单站过顶", .12, .03, .10, .02, 600., 4800., 32e3),
    Link("LEO_RELAY", "低轨天基中继", .45, .08, .40, .06, 2400., 300., 16e3),
    Link("GEO_SYNC", "高轨同步通信星", .65, .05, .60, .05, 0., 0., 16e3),
    Link("LUNAR_SOUTH_POLE", "月球南极", 2.5, .6, 2.3, .5, 10800., 25200., 8e3),
)}


def presets():
    """The kinds of link there are to choose from, as data."""
    return [asdict(link) for link in PRESETS.values()]


class LinkEmulator:
    def __init__(self, link="LOCAL_BENCH", seed=0, epoch_s=0., buffer_bytes=4_000_000):
        """``epoch_s`` is when a contact began; ``buffer_bytes`` how much can wait on board before the oldest of the least pressing is let go."""
        self.link = PRESETS[link] if isinstance(link, str) else link
        self.epoch, self.room = float(epoch_s), int(buffer_bytes)
        self._rng = np.random.default_rng(seed)
        self._order = 0
        self._crossing = {"up": [], "down": []}
        self._latest = {"up": -np.inf, "down": -np.inf}
        # What waits on board: a heap of [priority, handed over at, order, kind, payload, still waiting].
        self._waiting, self._count, self._held, self._newest = [], 0, 0, {}
        self._free_at = -np.inf
        self._sending = None
        self.lost = {"up": 0, "down": 0}
        self.let_go = 0

    def in_contact(self, now):
        link = self.link
        return not link.gap_s or (now - self.epoch) % (link.contact_s + link.gap_s) < link.contact_s

    def until_change(self, now):
        """Seconds until contact is lost, or until it is regained; infinite on a link that is never out of contact."""
        link = self.link
        if not link.gap_s:
            return np.inf
        into = (now - self.epoch) % (link.contact_s + link.gap_s)
        return link.contact_s - into if into < link.contact_s else link.contact_s + link.gap_s - into

    def _after(self, start, took):
        """When ``took`` seconds of contact have gone by from ``start``: sending stops at loss of contact and goes on at the next."""
        link = self.link
        if not link.gap_s:
            return start + took
        cycle = link.contact_s + link.gap_s
        # Counted in whole passes, so that no step of time too small to register can stall it.
        passes, into = divmod(start - self.epoch, cycle)
        if into >= link.contact_s - 1e-9:
            passes, into = passes + 1, 0.
        while took > link.contact_s - into:
            passes, took, into = passes + 1, took - (link.contact_s - into), 0.
        return self.epoch + passes * cycle + into + took

    def _cross(self, way, sent_at, payload, kind):
        """Put a message on its way, to arrive after the link's delay; nothing overtakes what was sent before it."""
        delay, jitter = (self.link.up_s, self.link.up_jitter_s) if way == "up" else (self.link.down_s, self.link.down_jitter_s)
        if self._rng.random() < self.link.loss:
            self.lost[way] += 1
            return None
        arrives = max(self._latest[way], sent_at + max(0., delay + (self._rng.normal(0., jitter) if jitter else 0.)))
        self._latest[way] = arrives
        self._order += 1
        heapq.heappush(self._crossing[way], (arrives, self._order, kind, bytes(payload)))
        return arrives

    def uplink(self, now, payload, kind="plan"):
        """Send a message up. Refused when there is no contact: nothing is queued on the ground to go up unseen later. Returns when it will arrive, or None if the link loses it."""
        if not self.in_contact(now):
            raise Refused(f"当前处于测控盲区，{self.until_change(now):.0f} 秒后恢复通联")
        return self._cross("up", now, payload, kind)

    def _wait(self, since, priority, kind, payload):
        self._order += 1
        entry = [int(priority), float(since), self._order, kind, bytes(payload), True]
        heapq.heappush(self._waiting, entry)
        self._count, self._held = self._count + 1, self._held + len(entry[4])
        return entry

    def _leave(self, entry):
        entry[5] = False
        self._count, self._held = self._count - 1, self._held - len(entry[4])

    def downlink(self, now, payload, kind="history", priority=HISTORY, fresh=False):
        """Hand a message to the link on board, to be sent down when there is contact and the channel is free. Messages are handed over in the order of time.

        ``fresh`` marks a message of which only the newest is worth sending at its priority, as the state is: one still waiting when a newer is handed over goes down with the past.
        """
        self._send(now)
        if fresh:
            before = self._newest.get(kind)
            if before is not None and before[5]:
                self._leave(before)
                self._wait(before[1], HISTORY, kind, before[4])
        entry = self._wait(now, priority, kind, payload)
        if fresh:
            self._newest[kind] = entry
        while self._held > self.room and self._count > 1:
            # Over what can be kept: the oldest of the least pressing goes, never the message just handed over.
            self._leave(max((held for held in self._waiting if held[5] and held is not entry), key=lambda held: (held[0], -held[1])))
            self.let_go += 1

    def _send(self, now):
        """Send down what the channel has had time for by ``now``, one message at a time, the most pressing first."""
        while self._count:
            while not self._waiting[0][5]:
                heapq.heappop(self._waiting)
            entry = self._waiting[0]
            start = self._after(max(self._free_at, entry[1]), 0.)
            if start > now:
                return
            heapq.heappop(self._waiting)
            self._leave(entry)
            took = 8. * len(entry[4]) / self.link.down_bps if self.link.down_bps else 0.
            self._free_at = self._after(start, took)
            self._sending = (start, self._free_at, entry[3], len(entry[4]))
            self._cross("down", self._free_at, entry[4], entry[3])

    def next_arrival(self, way):
        """When the next message now on its way will arrive, or None when none is."""
        return self._crossing[way][0][0] if self._crossing[way] else None

    def arrived(self, now, way):
        """The messages that have come through one way by now, in the order they arrived, each as (when, kind, payload)."""
        if way == "down":
            self._send(now)
        through = []
        while self._crossing[way] and self._crossing[way][0][0] <= now:
            when, _, kind, payload = heapq.heappop(self._crossing[way])
            through.append((when, kind, payload))
        return through

    def status(self, now):
        """How the link stands, for whoever shows it: contact and how long until that changes (None on a link never out of contact), how long a contact and a gap last and when a contact began, what waits on board, and how far the message now going down has got."""
        self._send(now)
        going = None
        if self._sending and self._sending[0] <= now < self._sending[1]:
            start, done, kind, size = self._sending
            going = {"kind": kind, "bytes": size, "sent": (now - start) / (done - start), "done_in_s": done - now}
        return {"link": self.link.name, "about": self.link.about, "contact": bool(self.in_contact(now)), "until_change_s": float(self.until_change(now)) if self.link.gap_s else None,
                "contact_s": self.link.contact_s, "gap_s": self.link.gap_s, "epoch_s": self.epoch,
                "waiting": self._count, "waiting_bytes": self._held, "sending": going,
                "lost": dict(self.lost), "let_go": self.let_go}
