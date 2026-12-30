import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from autofdx.config import CALIBRATION_ITEMS, build_default_config
from autofdx.state import RuntimeState
from autofdx.ui_panel import CALIBRATION_GROUPS, ControlPanel
from autofdx.ui_theme import install_theme
from autofdx import win_window


class PanelTests(unittest.TestCase):
    def test_groups_cover_each_calibration_once(self):
        self.assertCountEqual(
            (key for _, group in CALIBRATION_GROUPS for key in group),
            (key for key, _ in CALIBRATION_ITEMS),
        )

    def test_calibration_filter_and_locked_items(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        root.geometry("460x520")
        install_theme(root)
        clicks = []

        def noop():
            return None

        view = ControlPanel(
            root, pause=noop, exit_app=noop, toggle_pin=noop, select_page=noop,
            trigger_item=clicks.append, force_like=noop, force_like_var=tk.BooleanVar(master=root),
        )
        page = view.calibration
        view.show_page("calibration")
        page.refresh({"start": True})
        root.update()
        self.assertTrue(page.scrollbar.winfo_ismapped())
        self.assertLess(page.canvas.yview()[1], 1)
        self.assertTrue(page.items["bar_female"].instate(["disabled"]))
        self.assertIn(f"1 / {len(CALIBRATION_ITEMS)}", page._progress_text.cget("text"))
        page._filter_pending.invoke()
        root.update_idletasks()
        self.assertFalse(page.items["start"].winfo_ismapped())
        self.assertTrue(page.items["finish"].winfo_ismapped())
        page.refresh({"start": True, "sensitive_progress_bar": True})
        self.assertTrue(page.items["bar_female"].instate(["!disabled"]))
        page.items["bar_female"].invoke()
        self.assertEqual(clicks, ["bar_female"])
        page.refresh(dict.fromkeys(dict(CALIBRATION_ITEMS), True))
        root.update_idletasks()
        self.assertTrue(page._empty.winfo_ismapped())
        self.assertFalse(page.items["finish"].winfo_ismapped())

    def test_console_navigation_status_and_settings(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        from autofdx import ui

        class FakeStore:
            data = build_default_config()

            def save(self):
                pass

        store = FakeStore()
        state = RuntimeState()
        captured = []
        errors = []
        focus = Mock(return_value=True)
        warnings = Mock()
        root.report_callback_exception = lambda _, exc, tb: errors.append(exc.with_traceback(tb))

        def load_panel(*args, **kwargs):
            view = ControlPanel(*args, **kwargs)
            captured.append(view)
            return view

        def scenario():
            view, = captured
            root.update_idletasks()
            self.assertTrue(state.manual_pause)
            self.assertEqual(view.flow_label.cget("text"), "等待开始")
            if win_window._user32 is not None:
                # Explorer needs APPWINDOW, not TOOLWINDOW, on the outer HWND.
                for pinned in (True, False, True):
                    self.assertEqual(bool(root.attributes("-topmost")), pinned)
                    self.assertTrue(root.overrideredirect())
                    hwnd = win_window.top_level_handle(root)
                    style = win_window._user32.GetWindowLongW(hwnd, win_window.GWL_EXSTYLE)
                    self.assertTrue(style & win_window.WS_EX_APPWINDOW)
                    self.assertFalse(style & win_window.WS_EX_TOOLWINDOW)
                    self.assertEqual(view.pin_button.cget("text") == "置顶中", pinned)
                    view.pin_button.invoke()
                    root.update()
            home_height = root.winfo_height()
            view.calibration_button.invoke()
            root.update_idletasks()
            self.assertGreater(root.winfo_height(), home_height)
            self.assertTrue(view.calibration.winfo_ismapped())
            view.settings_button.invoke()
            root.update_idletasks()
            self.assertFalse(view.calibration.winfo_ismapped())
            self.assertTrue(view.settings.winfo_ismapped())
            self.assertTrue(view.settings.scrollbar.winfo_ismapped())
            like = next(
                child for row in view.settings.body.winfo_children()
                for child in row.winfo_children()
                if child.winfo_class() == "TCheckbutton" and "启用点赞" in child.cget("text")
            )
            view.force_like.invoke()
            self.assertTrue(store.data["like_force_next"])
            like.invoke()
            self.assertFalse(store.data["like_force_next"])
            self.assertTrue(view.force_like.instate(["disabled"]))

            long_status = "测试长状态不会挤占操作区。" * 20
            state.set_status(long_status)
            view.set_status(True, long_status, "等待播片")
            self.assertTrue(view.flow_label.cget("text").endswith("…"))
            view.details_button.invoke()
            self.assertIn(long_status, view._detail_text.get())
            self.assertIn("当前阶段：等待播片", view._detail_text.get())
            view.pause_button.invoke()
            root.update_idletasks()
            self.assertFalse(state.manual_pause)
            self.assertIsNone(view.page)
            self.assertIsNone(view._detail_window)
            self.assertEqual(root.winfo_height(), home_height)
            state.emergency_pause("F1 紧急暂停")

        def run_scenario():
            try:
                scenario()
            except Exception as exc:
                errors.append(exc)
                root.quit()
            else:
                root.after(100, request_preview)

        def request_preview():
            try:
                focus.assert_called_once_with(root, captured[0].title)
                self.assertTrue(state.manual_pause)
                state.preview_requested.set()
                root.after(250, verify_preview_selector)
            except Exception as exc:
                errors.append(exc)
                root.quit()

        def verify_preview_selector():
            try:
                selector = next(
                    child for child in root.winfo_children()
                    if isinstance(child, tk.Toplevel) and child.title() == "选择要显示的标定项"
                )
                card, = selector.winfo_children()
                widgets = [child for row in card.winfo_children() for child in row.winfo_children()]
                next(w for w in widgets if w.winfo_class() == "TCheckbutton" and w.cget("text") == "开始按钮").invoke()
                next(w for w in widgets if w.winfo_class() == "TButton" and w.cget("text") == "显示预览").invoke()
                self.assertEqual(state.calibration_overlay_selected_keys, ["start"])
                self.assertEqual(state.calibration_overlay_phase, "showing")
            except Exception as exc:
                errors.append(exc)
                root.quit()
            else:
                root.after(300, verify_preview_overlay)

        def verify_preview_overlay():
            try:
                self.assertTrue(any(isinstance(child, tk.Toplevel) and child.title() == "all-calibration-debug"
                                    for child in root.winfo_children()))
                captured[0].preview_button.invoke()
            except Exception as exc:
                errors.append(exc)
                root.quit()
            else:
                root.after(300, verify_preview_closed)

        def verify_preview_closed():
            try:
                self.assertFalse(any(isinstance(child, tk.Toplevel) for child in root.winfo_children()))
                self.assertEqual(state.calibration_overlay_phase, "idle")
                view = captured[0]
                view.calibration_button.invoke()
                view.calibration.items["start"].invoke()
                root.after(100, verify_calibration)
            except Exception as exc:
                errors.append(exc)
                root.quit()

        def verify_calibration():
            try:
                overlay = next(
                    child for child in root.winfo_children()
                    if isinstance(child, tk.Toplevel) and child.title().startswith("标定:")
                )
                self.assertTrue(state.calibration_active)
                self.assertTrue(state.manual_pause)
                root.tk.call(overlay.protocol("WM_DELETE_WINDOW"))
                self.assertFalse(state.calibration_active)
                window_service.get_visible_game_region = Mock(side_effect=RuntimeError("游戏窗口已最小化"))
                captured[0].calibration.items["start"].invoke()
                root.after(100, verify_calibration_error)
            except Exception as exc:
                errors.append(exc)
                root.quit()

        def verify_calibration_error():
            try:
                warnings.assert_called_once_with("无法打开标定", "游戏窗口已最小化", parent=root)
                self.assertFalse(state.calibration_active)
                self.assertTrue(state.manual_pause)
            except Exception as exc:
                errors.append(exc)
            finally:
                root.quit()

        region = lambda: (20, 20, 960, 540)
        window_service = SimpleNamespace(get_window_region=region, get_visible_game_region=region, activate_game=lambda: True)
        root.after(100, run_scenario)
        try:
            with (patch.object(ui.tk, "Tk", return_value=root), patch.object(ui, "ControlPanel", load_panel),
                  patch.object(ui, "focus_console", focus), patch.object(ui.messagebox, "showwarning", warnings)):
                ui.launch_floating_window(store, state, window_service)
        finally:
            root.destroy()
        if errors:
            raise errors[0]


if __name__ == "__main__":
    unittest.main()
