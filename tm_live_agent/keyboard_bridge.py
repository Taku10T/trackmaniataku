from __future__ import annotations
import ctypes
import time
import threading
from dataclasses import dataclass
import numpy as np

# Standard hardware scan codes for arrow keys
DIK_UP = 0x48
DIK_LEFT = 0x4B
DIK_RIGHT = 0x4D
DIK_DOWN = 0x50
DIK_RETURN = 0x1C  # Enter key
DIK_DELETE = 0x53  # Restart race in many TrackMania setups

# C struct definitions for SendInput
PUL = ctypes.POINTER(ctypes.c_ulong)
class KeyBdInput(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_ushort),
                ("wScan", ctypes.c_ushort),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", PUL)]

class HardwareInput(ctypes.Structure):
    _fields_ = [("uMsg", ctypes.c_ulong),
                ("wParamL", ctypes.c_short),
                ("wParamH", ctypes.c_ushort)]

class MouseInput(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long),
                ("dy", ctypes.c_long),
                ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong),
                ("time",ctypes.c_ulong),
                ("dwExtraInfo", PUL)]

class Input_I(ctypes.Union):
    _fields_ = [("ki", KeyBdInput),
                 ("mi", MouseInput),
                 ("hi", HardwareInput)]

class Input(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong),
                ("ii", Input_I)]

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
KEYEVENTF_EXTENDEDKEY = 0x0001
INPUT_KEYBOARD = 1

def press_key(hexKeyCode):
    extra = ctypes.c_ulong(0)
    ii_ = Input_I()
    flags = KEYEVENTF_SCANCODE | KEYEVENTF_EXTENDEDKEY
    ii_.ki = KeyBdInput(0, hexKeyCode, flags, 0, ctypes.pointer(extra))
    x = Input(ctypes.c_ulong(INPUT_KEYBOARD), ii_)
    ctypes.windll.user32.SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))

def release_key(hexKeyCode):
    extra = ctypes.c_ulong(0)
    ii_ = Input_I()
    flags = KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP | KEYEVENTF_EXTENDEDKEY
    ii_.ki = KeyBdInput(0, hexKeyCode, flags, 0, ctypes.pointer(extra))
    x = Input(ctypes.c_ulong(INPUT_KEYBOARD), ii_)
    ctypes.windll.user32.SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))

@dataclass
class ControlCommand:
    steer: float = 0.0       # -1 full left, +1 full right
    accelerate: float = 0.0  # 0.0 to 1.0 throttle
    brake: bool = False

@dataclass
class Telemetry:
    connected: bool = True
    race_time_ms: int = 0
    speed_kmh: float = 0.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_pitch_roll: tuple[float, float, float] = (0.0, 0.0, 0.0)
    checkpoint_current: int = 0
    checkpoint_target: int = 0
    finished: bool = False

class KeyboardBridge:
    def __init__(self, server_name: str = ""):
        self._lock = threading.RLock()
        self._active = False
        self._command = ControlCommand()
        self._keys_pressed = set()
        
        # Background thread to "pulse" steering for analog simulation
        self._thread = threading.Thread(target=self._run_loop, daemon=True)

    def start(self):
        self._thread.start()

    def wait_until_connected(self, timeout_s: float = 10.0) -> bool:
        return True

    def set_active(self, active: bool):
        with self._lock:
            self._active = active
            if not active:
                self._command = ControlCommand()
                self._release_all()

    def set_command(self, command: ControlCommand):
        with self._lock:
            self._command = ControlCommand(
                steer=float(np.clip(command.steer, -1.0, 1.0)),
                accelerate=float(np.clip(command.accelerate, 0.0, 1.0)),
                brake=bool(command.brake),
            )

    def release(self):
        self.set_command(ControlCommand())
        self.set_active(False)

    def respawn(self):
        # Restart from the beginning of the run. Delete is the usual restart key
        # in TrackMania; Enter twice is kept as a fallback for menu/retry setups.
        self.release()
        press_key(DIK_DELETE)
        time.sleep(0.08)
        release_key(DIK_DELETE)
        time.sleep(0.20)
        press_key(DIK_RETURN)
        time.sleep(0.05)
        release_key(DIK_RETURN)
        time.sleep(0.15)
        press_key(DIK_RETURN)
        time.sleep(0.05)
        release_key(DIK_RETURN)

    def get_telemetry(self) -> Telemetry:
        # We have no real telemetry without TMInterface
        return Telemetry()

    def _sync_key(self, scan_code, should_be_pressed):
        is_pressed = scan_code in self._keys_pressed
        if should_be_pressed and not is_pressed:
            press_key(scan_code)
            self._keys_pressed.add(scan_code)
        elif not should_be_pressed and is_pressed:
            release_key(scan_code)
            self._keys_pressed.remove(scan_code)

    def _release_all(self):
        for code in list(self._keys_pressed):
            release_key(code)
        self._keys_pressed.clear()

    def _run_loop(self):
        dt = 0.01  # 100Hz; small steering pulses need a faster sampler.
        pulse_period = 0.08  # Shorter PWM period feels more responsive in TMNF.
        min_steer_duty = 0.35  # Nonzero steering must press long enough to register.
        steer_deadzone = 0.03
        pulse_timer = 0.0
        
        while True:
            with self._lock:
                cmd = self._command
                active = self._active
                
            if not active:
                time.sleep(dt)
                continue

            # Digital brake
            self._sync_key(DIK_DOWN, cmd.brake)

            # PWM analog steering and throttle
            steer_val = cmd.steer
            throttle_val = cmd.accelerate
            pulse_timer += dt
            if pulse_timer > pulse_period:
                pulse_timer -= pulse_period

            # Throttle PWM
            should_accelerate = pulse_timer <= (throttle_val * pulse_period)
            self._sync_key(DIK_UP, should_accelerate)

            # Steering PWM. Give small corrections a real minimum duty cycle;
            # otherwise TMNF often never sees the left/right key press.
            abs_steer = abs(steer_val)
            if abs_steer >= steer_deadzone:
                steer_duty = min_steer_duty + (1.0 - min_steer_duty) * abs_steer
            else:
                steer_duty = 0.0
            should_steer = pulse_timer <= (steer_duty * pulse_period)
            
            if should_steer and steer_val < -steer_deadzone:
                self._sync_key(DIK_LEFT, True)
                self._sync_key(DIK_RIGHT, False)
            elif should_steer and steer_val > steer_deadzone:
                self._sync_key(DIK_LEFT, False)
                self._sync_key(DIK_RIGHT, True)
            else:
                self._sync_key(DIK_LEFT, False)
                self._sync_key(DIK_RIGHT, False)
                
            time.sleep(dt)
