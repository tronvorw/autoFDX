import logging
import threading
from contextlib import contextmanager
from time import time

from .run_log import log_status


class InputCancelled(Exception):
    """The input sequence was invalidated; never treat it as an action failure."""


class RuntimeState:
    """运行态：流程状态、暂停/停止控制、循环计数。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.i = 0
        self.debug = False
        self.info = "init"
        self.mark = "+"
        self.cum_mode = 2
        self.op_time = time()
        self.current_status = "init"
        # 画面阶段由场景识别更新，与脚本的 current_status 分开。
        self.scene_label = "—"
        self.scene_matched_templates = []
        # 启动默认暂停，避免脚本一打开就接管鼠标。
        self._input_lock = threading.RLock()
        self._input_event = threading.Event()
        self._input_thread = threading.local()
        self._held_inputs = {}
        self._manual_pause = True
        self._stop_requested = False
        self.pending_calibration = None
        self.calibration_active = False
        self.focus_console_requested = False
        self.resume_requested = None
        self.resume_generation = 0
        self.preview_requested = threading.Event()
        # 标记“刚完成标定，等待用户点击继续运行”。
        self.calibration_updated = False
        # F12 调试：空闲 -> 选择项目 -> 显示所选项目 -> 空闲。
        self.show_all_calibration_overlay = False
        self.calibration_overlay_phase = "idle"
        # F12 选中的标定项 key 列表，仅用于调试显示。
        self.calibration_overlay_selected_keys = []

    def set_status(self, text):
        self.current_status = text

    @property
    def manual_pause(self):
        return self._manual_pause

    @manual_pause.setter
    def manual_pause(self, value):
        with self._input_lock:
            was_paused = self._manual_pause
            self._manual_pause = bool(value)
            if self._manual_pause and not was_paused:
                self.cancel_inputs()

    @property
    def stop_requested(self):
        return self._stop_requested

    @stop_requested.setter
    def stop_requested(self, value):
        with self._input_lock:
            self._stop_requested = bool(value)
            if value:
                self.cancel_inputs()

    def cancel_inputs(self):
        with self._input_lock:
            self._input_event.set()
            self._input_event = threading.Event()
            releases = tuple(self._held_inputs.values())
            self._held_inputs.clear()
            for release in releases:
                try:
                    release()
                except Exception:
                    logging.exception("Could not release held script input")

    def emergency_pause(self, source, *, focus=True):
        with self._input_lock:
            self._manual_pause = True
            self.resume_requested = None
            self.cancel_inputs()
            self.focus_console_requested = focus
            self.set_status(source)

    def request_resume(self, source):
        with self._input_lock:
            if self.manual_pause and not (self.calibration_active or self.pending_calibration or self.stop_requested):
                self.resume_requested = (source, object())
                self.focus_console_requested = False
                return self.resume_requested
            return None

    def finish_resume(self, request, status, *, success):
        with self._input_lock:
            if request is not self.resume_requested or request is None:
                return False
            self.resume_requested = None
            self.set_status(status)
            if success and not (self.pending_calibration or self.calibration_active or self.stop_requested):
                self.cancel_inputs()
                self.calibration_updated = False
                self.resume_generation += 1
                self._manual_pause = False
            return True

    def input_token(self):
        with self._input_lock:
            session = getattr(self._input_thread, "session", None)
            return session[0] if session else self._input_event

    @contextmanager
    def input_session(self, *, allow_paused=False, token=None):
        previous = getattr(self._input_thread, "session", None)
        with self._input_lock:
            self._input_thread.session = previous or (token or self._input_event, allow_paused)
        try:
            self.check_input()
            yield
        finally:
            self._input_thread.session = previous

    def _active_input_event(self):
        event, allow_paused = getattr(self._input_thread, "session", None) or (self._input_event, False)
        if (event.is_set() or self.stop_requested or self.pending_calibration is not None
                or ((self.manual_pause or self.calibration_active) and not allow_paused)):
            raise InputCancelled()
        return event

    def check_input(self):
        with self._input_lock:
            self._active_input_event()

    def dispatch_input(self, send, *args, **kwargs):
        # Serialize just one OS input event with pause, not waits or recognition.
        with self._input_lock:
            self._active_input_event()
            return send(*args, **kwargs)

    def hold_input(self, down, up, seconds):
        token = object()
        with self._input_lock:
            self._active_input_event()
            if not down():
                return False
            self._held_inputs[token] = up
        try:
            self.wait_input(seconds)
        finally:
            with self._input_lock:
                release = self._held_inputs.pop(token, None)
                released = release() if release else False
        return released

    def wait_input(self, seconds):
        with self._input_lock:
            event = self._active_input_event()
        if event.wait(max(0.0, seconds)):
            raise InputCancelled()
        self.check_input()

    def should_interrupt(self):
        return self.manual_pause or self.calibration_active or self.pending_calibration is not None or self.stop_requested

    def switch_mark(self):
        self.mark = "-" if self.mark == "+" else "+"

    def log(self, buf):
        # 复用原打印逻辑，避免用户使用习惯变化。
        self.set_status(buf)
        # 注意：禁止在此处注入任何真实按键（例如 pyautogui.press("1")）。
        # 旧版曾用「长时间重复同一条日志则按 1」做调试，会导致未进入主流程、
        # 甚至未点击「继续」时仍偶发按键，与业务完全无关。
        if buf != self.info:
            self.op_time = time()
            self.info = buf
            log_status(buf)
        else:
            print(f"\r{self.mark}", end="")
            self.switch_mark()
