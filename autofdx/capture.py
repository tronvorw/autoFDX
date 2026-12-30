"""
屏幕截图：优先 mss（Windows GDI BitBlt），失败时回退 pyautogui。

mss 实例不是线程安全的，所有抓取都走同一把锁。返回的数组是独立 BGR 图，
调用方可安全裁切；不要在外部长期持有后再假设它仍对应当前画面。
"""

from __future__ import annotations

import threading

import numpy as np
import pyautogui

try:
    import mss
except Exception:  # pragma: no cover - 安装缺失时走回退
    mss = None


class ScreenCapture:
    """按屏幕绝对坐标抓取 BGR 图像。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._mss = None
        self.backend = "pyautogui"
        if mss is not None:
            try:
                self._mss = mss.MSS()
                self.backend = "mss"
            except Exception:
                self._mss = None
                self.backend = "pyautogui"

    def grab_bgr(self, left, top, width, height):
        left = int(left)
        top = int(top)
        width = int(width)
        height = int(height)
        if width <= 0 or height <= 0:
            raise ValueError(f"截图区域非法: {(left, top, width, height)}")

        with self._lock:
            if self._mss is not None:
                try:
                    shot = self._mss.grab(
                        {"left": left, "top": top, "width": width, "height": height}
                    )
                    # mss 输出 BGRA，OpenCV 后续按 BGR 处理。
                    return np.asarray(shot, dtype=np.uint8)[:, :, :3].copy()
                except Exception:
                    self._mss = None
                    self.backend = "pyautogui"

            img = pyautogui.screenshot(region=(left, top, width, height))
            rgb = np.asarray(img)
            return rgb[:, :, ::-1].copy()


_SHARED_CAPTURE = None
_SHARED_LOCK = threading.Lock()


def shared_capture():
    """进程内复用同一个截图器，避免反复创建 mss 上下文。"""
    global _SHARED_CAPTURE
    with _SHARED_LOCK:
        if _SHARED_CAPTURE is None:
            _SHARED_CAPTURE = ScreenCapture()
        return _SHARED_CAPTURE
