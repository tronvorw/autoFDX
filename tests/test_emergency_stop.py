import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from autofdx import actions, automation, win_window
from autofdx.config import build_default_config
from autofdx.state import InputCancelled, RuntimeState


class EmergencyStopTests(unittest.TestCase):
    def test_cursor_is_not_released_or_moved_if_foreground_switch_fails(self):
        root, title, user32 = Mock(), Mock(), Mock()
        with (patch.object(win_window, "_user32", user32),
              patch.object(win_window, "top_level_handle", return_value=123),
              patch.object(win_window, "activate_window", return_value=False)):
            self.assertFalse(win_window.focus_console(root, title))
        user32.ClipCursor.assert_not_called()
        user32.SetCursorPos.assert_not_called()
        root.focus_set.assert_not_called()

    def test_second_stop_invalidates_pending_resume(self):
        state = RuntimeState()
        request = state.request_resume("F1")
        state.emergency_pause("F1 紧急暂停")
        self.assertFalse(state.finish_resume(request, "继续运行", success=True))
        self.assertTrue(state.manual_pause)

    def test_release_held_input_before_focus_and_drop_stale_sequence(self):
        state = RuntimeState()
        state.manual_pause = False
        entered = threading.Event()
        releases = Mock(return_value=True)
        sends = Mock()
        state_wait = state.wait_input
        errors = []

        def wait(seconds):
            entered.set()
            return state_wait(seconds)

        state.wait_input = wait

        def worker():
            try:
                with state.input_session():
                    try:
                        state.hold_input(lambda: True, releases, 60)
                    except InputCancelled:
                        # Even if the UI resumes before this thread reaches its next call,
                        # the interrupted sequence is not eligible to emit events again.
                        self.assertRaises(InputCancelled, state.dispatch_input, sends)
                    else:
                        self.fail("Hold did not stop on pause")
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        self.assertTrue(entered.wait(2))
        state.emergency_pause("F1 紧急暂停")
        releases.assert_called_once()
        self.assertTrue(state.focus_console_requested)
        ticket = state.request_resume("F1")
        self.assertTrue(state.finish_resume(ticket, "继续运行", success=True))
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        sends.assert_not_called()
        releases.assert_called_once()
        with state.input_session():
            state.dispatch_input(sends)
        sends.assert_called_once()

    def test_move_camera_deployment_does_not_finish_rotation_after_pause(self):
        state = RuntimeState()
        state.manual_pause = False
        store = SimpleNamespace(data=build_default_config())
        window = SimpleNamespace(get_window_region=lambda: (0, 0, 960, 540))
        vision = SimpleNamespace(layout=None, match=lambda _key: None)
        game = actions.GameActions(store, state, window, vision)
        started = threading.Event()
        events = []
        results = []

        def button(up=False):
            events.append("up" if up else "down")
            if not up:
                started.set()
            return True

        def deploy():
            try:
                with state.input_session():
                    game.move_camera_burst_deploy_check(duration_sec=5)
                results.append("completed")
            except InputCancelled:
                results.append("cancelled")

        with (patch.object(actions, "_send_left_button", button),
              patch.object(actions, "_send_relative_move", lambda *_args: events.append("move") or True),
              patch.object(actions.pyautogui, "moveTo", lambda *_args: events.append("center")),
              patch.object(actions.pyautogui, "size", return_value=(960, 540))):
            thread = threading.Thread(target=deploy, daemon=True)
            thread.start()
            self.assertTrue(started.wait(3))
            state.emergency_pause("F1 紧急暂停")
            snapshot = list(events)
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertEqual(results, ["cancelled"])
        self.assertEqual(events, snapshot)
        self.assertIn("down", events)
        self.assertEqual(events.count("up"), events.count("down"))

    def test_resume_rechecks_current_experiment_without_opening_panel(self):
        state = RuntimeState()
        state.manual_pause = False
        store = SimpleNamespace(data=build_default_config())
        game = Mock()
        game.has_body_part_switch_visible.return_value = False
        engine = automation.AutomationEngine(store, state, Mock(), Mock(), game)
        engine._ensure_experiment_switch_ready = Mock(return_value=True)
        engine._deploy_current_experiment_card = Mock(side_effect=[InputCancelled(), True])
        engine._deployment_pending = True
        engine._experiment_card_index = 7
        with self.assertRaises(InputCancelled):
            engine._run_experiment_switch_bootstrap()
        self.assertTrue(engine._deployment_pending)
        self.assertEqual(engine._experiment_card_index, 7)
        self.assertTrue(engine._run_experiment_switch_bootstrap())
        self.assertFalse(engine._deployment_pending)
        self.assertEqual(engine._experiment_card_index, 7)
        game.press_experiment_switch_hotkey.assert_not_called()

    def test_holding_f1_never_toggles_back_to_running(self):
        state = RuntimeState()
        state.manual_pause = False
        engine = automation.AutomationEngine(
            SimpleNamespace(data=build_default_config()), state, Mock(), Mock(), Mock(),
        )
        callbacks = {}

        def hook_key(key, action, **_kwargs):
            callbacks[key] = action
            return action

        with (patch.object(automation.keyboard, "hook_key", hook_key),
              patch.object(automation.keyboard, "add_hotkey", return_value=object())):
            engine._register_hotkeys()
            for _ in range(10):
                callbacks["f1"](SimpleNamespace(event_type=automation.keyboard.KEY_DOWN))
            self.assertTrue(state.manual_pause)
            self.assertIsNone(state.resume_requested)
            callbacks["f1"](SimpleNamespace(event_type=automation.keyboard.KEY_UP))
            callbacks["f1"](SimpleNamespace(event_type=automation.keyboard.KEY_DOWN))
            self.assertEqual(state.resume_requested[0], "F1")
            self.assertTrue(state.manual_pause)
            callbacks["f12"](SimpleNamespace(event_type=automation.keyboard.KEY_DOWN))
            self.assertTrue(state.preview_requested.is_set())


if __name__ == "__main__":
    unittest.main()
