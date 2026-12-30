"""Read a standard gamepad through the GLFW instance owned by the MuJoCo viewer."""

import glfw
import numpy as np

from deploy.nabla_amp.sim2sim import CMD_MAX, CMD_MIN


class Gamepad:
    def __init__(self, device=-1, deadzone=None):
        if not -1 <= device <= glfw.JOYSTICK_LAST:
            raise ValueError(f"Gamepad ID must be between 0 and {glfw.JOYSTICK_LAST}")
        if deadzone is None:
            deadzone = 0.08
        if not 0 <= deadzone < 1:
            raise ValueError("--gamepad-deadzone must be in [0, 1)")
        self.devices = range(glfw.JOYSTICK_LAST + 1) if device == -1 else (device,)
        self.deadzone = deadzone
        self.active = None
        self.centered = False
        self.waiting = False

    def read(self):
        """Return [forward, left, yaw-left] once per policy step, after viewer startup."""
        if self.active is None:
            self.active = next((i for i in self.devices if glfw.joystick_is_gamepad(i)), None)
            if self.active is None:
                if not self.waiting:
                    print("Waiting for a GLFW gamepad. Check the connection and input permissions.")
                    self.waiting = True
                return np.zeros(3)
            self.waiting = False
            name = glfw.get_gamepad_name(self.active)
            print(f"Gamepad {self.active} ({name}) connected. Center the sticks to start.")

        state = glfw.get_gamepad_state(self.active)
        if state is None:
            print(f"Gamepad {self.active} disconnected. Command reset to zero.")
            self.active = None
            self.centered = False
            return np.zeros(3)

        # GLFW reports up and left as negative. The policy uses forward and left as positive.
        axes = state.axes
        sticks = -np.array([
            axes[glfw.GAMEPAD_AXIS_LEFT_Y],
            axes[glfw.GAMEPAD_AXIS_LEFT_X],
            axes[glfw.GAMEPAD_AXIS_RIGHT_X],
        ], dtype=float)
        if not np.isfinite(sticks).all():
            self.centered = False
            return np.zeros(3)
        if not self.centered:
            self.centered = bool(np.all(np.abs(sticks) <= self.deadzone))
            return np.zeros(3)
        magnitude = np.clip((np.abs(sticks) - self.deadzone) / (1 - self.deadzone), 0, 1)
        return magnitude * np.where(sticks >= 0, CMD_MAX, CMD_MIN)
