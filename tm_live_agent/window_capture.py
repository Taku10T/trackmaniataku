from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import mss
import numpy as np

import ctypes
import ctypes.wintypes

user32 = ctypes.windll.user32

class RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long)]

class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long),
                ("y", ctypes.c_long)]


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int


def list_visible_windows() -> list[tuple[int, str]]:
    """Return visible Windows window handles and titles."""
    windows: list[tuple[int, str]] = []

    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.wintypes.BOOL, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)

    def enum_handler(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value
                if title.strip():
                    windows.append((hwnd, title))
        return True

    user32.EnumWindows(WNDENUMPROC(enum_handler), 0)
    return windows


def find_window(title_substring: str) -> WindowInfo:
    """Find a visible window whose title contains title_substring.

    Returns the client-area rectangle in screen coordinates, which avoids title bars
    and borders. This is important for stable vision crops.
    """
    title_substring = title_substring.lower()
    match: Optional[tuple[int, str]] = None
    for hwnd, title in list_visible_windows():
        if title_substring in title.lower():
            match = (hwnd, title)
            break
    if match is None:
        titles = "\n".join(f"- {title}" for _, title in list_visible_windows()[:30])
        raise RuntimeError(
            f"Could not find a visible window containing '{title_substring}'.\n"
            f"Open TMNF windowed through TMInterface first. Visible windows:\n{titles}"
        )

    hwnd, title = match
    
    # Automatically bring the game window to the front!
    try:
        user32.SetForegroundWindow(hwnd)
        print(f"🎮 Brought TrackMania window (HWND {hwnd}) to the foreground.")
    except Exception as e:
        print(f"⚠️ Could not bring window to foreground: {e}")

    rect = RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))

    pt1 = POINT(rect.left, rect.top)
    user32.ClientToScreen(hwnd, ctypes.byref(pt1))
    screen_left, screen_top = pt1.x, pt1.y

    pt2 = POINT(rect.right, rect.bottom)
    user32.ClientToScreen(hwnd, ctypes.byref(pt2))
    screen_right, screen_bottom = pt2.x, pt2.y

    return WindowInfo(
        hwnd=hwnd,
        title=title,
        left=screen_left,
        top=screen_top,
        width=max(1, screen_right - screen_left),
        height=max(1, screen_bottom - screen_top),
    )


class WindowCapture:
    """Fast-ish screen capture of the TMNF client area using mss."""

    def __init__(
        self,
        title_substring: str = "TmForever",
        crop: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    ):
        self.title_substring = title_substring
        self.crop = crop
        self.sct = mss.mss()
        self.window = find_window(title_substring)

    def focus(self) -> None:
        """Bring the captured game window to the foreground for keyboard control."""
        try:
            user32.SetForegroundWindow(self.window.hwnd)
        except Exception:
            self.refresh_window()
            try:
                user32.SetForegroundWindow(self.window.hwnd)
            except Exception:
                pass

    def refresh_window(self) -> WindowInfo:
        self.window = find_window(self.title_substring)
        return self.window

    def get_bbox(self) -> dict[str, int]:
        w = self.window
        l_rel, t_rel, r_rel, b_rel = self.crop
        left = int(w.left + l_rel * w.width)
        top = int(w.top + t_rel * w.height)
        width = int((r_rel - l_rel) * w.width)
        height = int((b_rel - t_rel) * w.height)
        return {"left": left, "top": top, "width": max(1, width), "height": max(1, height)}

    def grab(self) -> np.ndarray:
        """Capture current window client area as BGR image."""
        bbox = self.get_bbox()
        img = np.array(self.sct.grab(bbox), dtype=np.uint8)
        # mss gives BGRA; OpenCV usually expects BGR.
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
