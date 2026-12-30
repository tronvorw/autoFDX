from time import monotonic

import pyautogui

from .config import WINDOW_TITLE
from .win_window import activate_window

# 窗口几何短缓存：同一识别周期内多次 match/裁切不必反复枚举窗口。
_REGION_CACHE_TTL_SEC = 0.05


class WindowService:
    """负责窗口定位和坐标转换。"""

    def __init__(self, config_store):
        self.config_store = config_store
        self._region_cache = None
        self._region_cache_ts = 0.0

    @property
    def config(self):
        return self.config_store.data

    def get_game_window(self):
        title = self.config.get("window_title", WINDOW_TITLE)
        wins = pyautogui.getWindowsWithTitle(title)
        if not wins:
            raise RuntimeError(f"未找到窗口：{title}")
        return wins[0]

    def get_window_region(self):
        now = monotonic()
        cached = self._region_cache
        if cached is not None and (now - self._region_cache_ts) <= _REGION_CACHE_TTL_SEC:
            return cached
        win = self.get_game_window()
        region = (win.left, win.top, win.width, win.height)
        self._region_cache = region
        self._region_cache_ts = now
        return region

    def get_visible_game_region(self):
        win = self.get_game_window()
        if win.isMinimized:
            raise RuntimeError("游戏窗口已最小化，请先恢复游戏窗口")
        region = (win.left, win.top, win.width, win.height)
        if region[2] <= 0 or region[3] <= 0:
            raise RuntimeError("无法读取游戏窗口尺寸")
        return region

    def activate_game(self):
        win = self.get_game_window()
        if win.isMinimized:
            raise RuntimeError("游戏窗口已最小化，请先恢复游戏窗口")
        return activate_window(win._hWnd)

    def denormalize_region(self, region):
        _, _, width, height = self.get_window_region()
        x1 = int(region[0] * width)
        y1 = int(region[1] * height)
        x2 = int(region[2] * width)
        y2 = int(region[3] * height)
        x1, x2 = sorted((max(0, x1), min(width, x2)))
        y1, y2 = sorted((max(0, y1), min(height, y2)))
        return x1, y1, x2, y2

    def denormalize_point(self, point):
        left, top, width, height = self.get_window_region()
        return int(left + point[0] * width), int(top + point[1] * height)
