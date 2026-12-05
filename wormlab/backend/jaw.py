from __future__ import annotations


class Jaw:
    """The two fingers of a gripper in simulation: how far apart they are, what they close on, and how hard they press.

    The fingers are driven together at a set speed. If something of a known
    width is between them they stop on it and the force rises with the
    further travel commanded, up to the grip force; with nothing between
    them they close completely and report that they hold nothing. Where the
    contact is and how stiff it is are assumptions of the simulation.
    """

    def __init__(self, spec):
        self.open_m = float(spec["open_m"])
        self.speed = float(spec["speed_m_s"])
        self.grip_force = float(spec["grip_force_n"])
        self.stiffness = float(spec["stiffness_n_per_m"])
        self.place()

    def place(self):
        """Put the fingers fully apart, without moving them there."""
        self.state = "open"
        self.wanted = False
        self.width = None
        self._command = self.open_m

    @property
    def opening_m(self):
        """The gap between the fingers. They cannot come closer than what is between them."""
        return self._command if self.width is None else max(self._command, self.width)

    @property
    def force_n(self):
        if self.width is None:
            return 0.
        return min(max(self.width - self._command, 0.) * self.stiffness, self.grip_force)

    @property
    def gripping(self):
        return self.state == "gripping"

    def close(self, width):
        """Drive the fingers together. ``width`` is what is between them, None for nothing."""
        self.wanted = True
        self.width = None if width is None else min(float(width), self.opening_m)
        self.state = "closing"

    def open(self):
        self.wanted = False
        self.state = "opening"

    def cancel(self):
        """Stop where they are. A grip already made is kept."""
        if self.state in ("closing", "opening"):
            self.state = "stopped"

    def advance(self, dt):
        if self.state == "closing":
            self._command -= self.speed * dt
            if self.width is not None and self.force_n >= self.grip_force:
                self._command = self.width - self.grip_force / self.stiffness
                self.state = "gripping"
            elif self.width is None and self._command <= 0:
                self._command = 0.
                self.state = "empty"
        elif self.state == "opening":
            self._command = min(self._command + self.speed * dt, self.open_m)
            if self._command >= self.open_m:
                self.width = None
                self.state = "open"

    def report(self):
        return {"state": self.state, "wanted": self.wanted, "opening_m": float(self.opening_m), "force_n": float(self.force_n)}
