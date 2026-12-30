import atexit
import ctypes
import logging
import os
import subprocess
import sys
import threading
from ctypes import wintypes
from pathlib import Path
from tkinter import messagebox

import keyboard

from autofdx.actions import GameActions
from autofdx.automation import AutomationEngine
from autofdx.config import ConfigStore
from autofdx.state import RuntimeState
from autofdx.ui import launch_floating_window
from autofdx.vision_service import VisionService
from autofdx.window_service import WindowService

SHOW_CONSOLE_ARG = "--show-console"
STD_INPUT_HANDLE = -10
ENABLE_QUICK_EDIT_MODE = 0x0040
ENABLE_EXTENDED_FLAGS = 0x0080


def prepare_log_console():
    """Prevent QuickEdit selection from blocking writes in the restart console."""
    if os.name != "nt" or SHOW_CONSOLE_ARG not in sys.argv[1:]:
        return
    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetStdHandle.argtypes = (wintypes.DWORD,)
        kernel.GetStdHandle.restype = wintypes.HANDLE
        kernel.GetConsoleMode.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.SetConsoleMode.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.SetConsoleTitleW.argtypes = (wintypes.LPCWSTR,)

        stdin = kernel.GetStdHandle(STD_INPUT_HANDLE)
        mode = wintypes.DWORD()
        if kernel.GetConsoleMode(stdin, ctypes.byref(mode)):
            flags = (mode.value | ENABLE_EXTENDED_FLAGS) & ~ENABLE_QUICK_EDIT_MODE
            if flags != mode.value and not kernel.SetConsoleMode(stdin, flags):
                logging.warning("Could not disable QuickEdit in the log console: %s", ctypes.get_last_error())
        kernel.SetConsoleTitleW("autoFDX 运行日志")
    except (AttributeError, OSError):
        logging.debug("Windows console configuration is unavailable", exc_info=True)


def hide_console_window_if_needed():
    """
    Windows 双击启动时隐藏控制台窗口，避免出现黑色 CMD 框。
    """
    if os.name != "nt" or SHOW_CONSOLE_ARG in sys.argv[1:]:
        return
    try:
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            # 0 = SW_HIDE
            ctypes.windll.user32.ShowWindow(hwnd, 0)
    except Exception:
        # 隐藏失败不影响主流程。
        pass


def setup_error_logging():
    """
    初始化错误日志：
    - 日志文件: logs/error.log
    - 记录未捕获异常与线程异常，便于排查用户现场问题。
    """
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "error.log"

    logging.basicConfig(
        filename=str(log_path),
        level=logging.ERROR,
        format="%(asctime)s [%(levelname)s] %(message)s",
        encoding="utf-8",
    )

    def _excepthook(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            return
        logging.exception("Unhandled exception", exc_info=(exc_type, exc_value, exc_traceback))

    def _thread_excepthook(args):
        logging.exception(
            "Unhandled thread exception",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook


def _release_keyboard_hooks_safely():
    """
    进程退出前释放 keyboard 全局钩子。
    即使工作线程未跑完 finally，也避免热键残留导致“关了窗口进程还在”的错觉。
    """
    try:
        keyboard.unhook_all()
    except Exception:
        pass


def _relaunch():
    entry = Path(__file__).resolve()
    python = Path(sys.executable)
    args = [arg for arg in sys.argv[1:] if arg != SHOW_CONSOLE_ARG]
    try:
        # pythonw 不会连接到日志控制台。优先使用当前安装/虚拟环境的配套解释器。
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
            if not python.is_file():
                raise FileNotFoundError(f"当前 Python 环境缺少控制台解释器：{python}")
        subprocess.Popen(
            [str(python), "-u", str(entry), *args, SHOW_CONSOLE_ARG],
            cwd=entry.parent,
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )
    except OSError as exc:
        logging.exception("Could not restart autoFDX")
        messagebox.showerror("重启失败", f"无法重新打开 autoFDX，请手动启动程序。\n\n{exc}")


def main():
    config_store = ConfigStore()
    config_store.load()

    state = RuntimeState()
    window_service = WindowService(config_store)
    vision_service = VisionService(config_store, state, window_service)
    actions = GameActions(config_store, state, window_service, vision_service)
    engine = AutomationEngine(config_store, state, window_service, vision_service, actions)

    # 使用 daemon 线程：关闭 UI 后主线程可结束进程；若 run_forever 未及时退出，不会无限挂死。
    # 热键释放由 run_forever.finally、atexit 与下方显式 unhook 三层兜底。
    worker = threading.Thread(target=engine.run_forever, daemon=True, name="autofdx-automation")
    worker.start()
    atexit.register(_release_keyboard_hooks_safely)

    try:
        restart_requested = launch_floating_window(
            config_store, state, window_service, replay_scroll=engine.request_scroll_replay,
            layout=vision_service.layout,
        )
    finally:
        # 确保旧实例先停止输入、释放全局热键，再启动新进程。
        state.stop_requested = True
        worker.join(timeout=5.0)
        _release_keyboard_hooks_safely()
        if worker.is_alive():
            logging.error(
                "后台自动化线程在 5s 内未结束，进程仍将退出（daemon）；若频繁出现请检查 loop_once 是否阻塞。"
            )

    if restart_requested:
        _relaunch()


if __name__ == "__main__":
    setup_error_logging()
    hide_console_window_if_needed()
    if SHOW_CONSOLE_ARG in sys.argv[1:]:
        prepare_log_console()
        print("autoFDX 正在启动。打开悬浮窗后默认暂停，按 F1 或点击「继续运行」开始。", flush=True)
    try:
        main()
    except Exception:
        logging.exception("Fatal error in main()")
        raise
