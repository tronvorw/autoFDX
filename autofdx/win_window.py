"""Use the real top-level HWND behind a Tk window."""

import ctypes
import sys
from ctypes import wintypes

GWL_EXSTYLE = -20
WS_EX_APPWINDOW = 0x00040000
WS_EX_TOOLWINDOW = 0x00000080

if sys.platform == "win32":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    _shell32.SetCurrentProcessExplicitAppUserModelID.argtypes = (wintypes.LPCWSTR,)
    _shell32.SetCurrentProcessExplicitAppUserModelID.restype = ctypes.c_long
    _user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
    _user32.GetAncestor.restype = wintypes.HWND
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
    _user32.SetForegroundWindow.restype = wintypes.BOOL
    _user32.SetWindowPos.argtypes = (wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, wintypes.UINT)
    _user32.SetWindowPos.restype = wintypes.BOOL
    _user32.ClipCursor.argtypes = (ctypes.POINTER(wintypes.RECT),)
    _user32.ClipCursor.restype = wintypes.BOOL
    _user32.SetCursorPos.argtypes = (ctypes.c_int, ctypes.c_int)
    _user32.SetCursorPos.restype = wintypes.BOOL
    _user32.GetCursorPos.argtypes = (ctypes.POINTER(wintypes.POINT),)
    _user32.GetCursorPos.restype = wintypes.BOOL
    _user32.GetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int)
    _user32.GetWindowLongW.restype = wintypes.LONG
    _user32.SetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.LONG)
    _user32.SetWindowLongW.restype = wintypes.LONG
    _user32.IsWindowVisible.argtypes = (wintypes.HWND,)
    _user32.IsWindowVisible.restype = wintypes.BOOL
    _user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
    _user32.ShowWindow.restype = wintypes.BOOL
else:
    _user32 = None
    _shell32 = None


def identify_console_app():
    if _shell32 is not None:
        # Use our own taskbar group rather than grouping with other Python windows.
        _shell32.SetCurrentProcessExplicitAppUserModelID("autoFDX.Desktop.ControlPanel")


def top_level_handle(window):
    child = window.winfo_id()
    return (_user32.GetAncestor(child, 2) or child) if _user32 else child  # GA_ROOT


def foreground_window():
    return _user32.GetForegroundWindow() if _user32 else None


def activate_window(handle):
    if _user32 is None:
        return False
    if foreground_window() != handle:
        _user32.SetForegroundWindow(handle)
    return foreground_window() == handle


def show_in_taskbar(window):
    """Make the undecorated Tk wrapper a taskbar/Alt+Tab window on Windows."""
    if _user32 is None:
        return False
    hwnd = top_level_handle(window)
    style = _user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    visible_style = (style | WS_EX_APPWINDOW) & ~WS_EX_TOOLWINDOW
    if visible_style == style:
        return True

    # Explorer re-evaluates taskbar eligibility when a changed window is shown again.
    visible = _user32.IsWindowVisible(hwnd)
    if visible:
        _user32.ShowWindow(hwnd, 0)  # SW_HIDE
    try:
        ctypes.set_last_error(0)
        old_style = _user32.SetWindowLongW(hwnd, GWL_EXSTYLE, visible_style)
        if not old_style and ctypes.get_last_error():
            return False
        # SWP_FRAMECHANGED | SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOMOVE | SWP_NOSIZE
        return bool(_user32.SetWindowPos(hwnd, None, 0, 0, 0, 0, 0x37))
    finally:
        if visible:
            _user32.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE


def set_overlay_z_order(window, topmost):
    if _user32:
        # SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE. 不改窗口合成/透明样式。
        return bool(_user32.SetWindowPos(top_level_handle(window), -1 if topmost else -2, 0, 0, 0, 0, 0x13))
    return False


def focus_console(window, title):
    """Release a game cursor clip only after the console owns the foreground."""
    window.lift()
    handle = top_level_handle(window)
    if not activate_window(handle):
        return False
    window.focus_set()
    if _user32:
        _user32.ClipCursor(None)
        x = title.winfo_rootx() + min(18, title.winfo_width() // 2)
        y = title.winfo_rooty() + title.winfo_height() // 2
        point = wintypes.POINT()
        return bool(_user32.SetCursorPos(x, y) and _user32.GetCursorPos(ctypes.byref(point))
                    and (point.x, point.y) == (x, y))
    return True
