import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from autofdx.actions import GameActions
from autofdx.auto_mode_vision import auto_mode_search_rect, detect_auto_mode
from autofdx.automation import AutomationEngine
from autofdx.config import build_default_config
from autofdx.state import RuntimeState
from autofdx.vision_service import VisionService


def _scene(mode, scene_color):
    rng = np.random.default_rng(42)
    gray = rng.integers(scene_color - 10, scene_color + 11, (185, 265), dtype=np.uint8)
    if mode is not None:
        on = mode == "on"
        # Hand-drawn UI fixture, not a crop of the recognition template.
        center_y = 94
        edge, inside, knob = (216, 79, 249) if on else (123, 44, 131)
        cv2.line(gray, (88, center_y), (140, center_y), edge, 25, cv2.LINE_AA)
        cv2.line(gray, (88, center_y), (140, center_y), inside, 21, cv2.LINE_AA)
        cv2.circle(gray, (140 if on else 88, center_y), 10, knob, -1, cv2.LINE_AA)
        cv2.putText(gray, mode.upper(), (92 if on else 104, center_y + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, knob, 2, cv2.LINE_AA)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class GameAutoModeVisionTests(unittest.TestCase):
    def test_reads_pill_and_knob_at_multiple_scales_with_different_backgrounds(self):
        for mode in ("on", "off", None):
            for scale in (.4, .75, 1, 1.4):
                for background in (35, 155, 225, 245):
                    with self.subTest(mode=mode, scale=scale, background=background):
                        roi = _scene(mode, background)[50:134, 43:190]
                        roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                        self.assertEqual(detect_auto_mode(roi, round(325 * scale)), mode)

    def test_bright_cursor_right_of_an_off_toggle_does_not_count_as_on(self):
        image = _scene("off", 30)
        cv2.circle(image, (157, 90), 7, (255, 255, 255), -1)
        self.assertNotEqual(detect_auto_mode(image[50:134, 43:190], 325), "on")

    def test_vision_anchors_to_male_bar_and_can_require_a_fresh_crop(self):
        vision = VisionService.__new__(VisionService)
        vision._progress_bar_calibrated = Mock(return_value=True)
        bar = (90, 0, 415, 5)
        vision._get_progress_bar_window_rect = Mock(return_value=bar)
        image = _scene("on", 32)
        vision.crop_window_bgr = Mock(side_effect=lambda x, y, r, b, **_: image[y:b, x:r])
        self.assertEqual(vision.observe_game_auto_mode(force=True), "on")
        vision._get_progress_bar_window_rect.assert_called_once_with("bar2")
        vision.crop_window_bgr.assert_called_once_with(*auto_mode_search_rect(bar), force=True)
        vision.crop_window_bgr.reset_mock()
        vision._progress_bar_calibrated.return_value = False
        self.assertIsNone(vision.observe_game_auto_mode())
        vision.crop_window_bgr.assert_not_called()


class GameAutoModeAutomationTests(unittest.TestCase):
    def setUp(self):
        self.state = RuntimeState()
        self.state.manual_pause = False
        self.config = SimpleNamespace(data=build_default_config())
        self.vision = Mock()
        self.window = Mock()
        self.actions = Mock()
        self.actions.ready_to_cum.return_value = None
        self.engine = AutomationEngine(self.config, self.state, self.window, self.vision, self.actions)
        self.engine._special_action_monitor_active = True

    def run_monitor_tick(self):
        with patch("autofdx.automation.sleep", side_effect=lambda _: self.engine._special_action_monitor_stop.set()):
            self.engine._special_action_monitor_loop()
        self.engine._special_action_monitor_stop.clear()

    def test_on_skips_special_action_decision_but_off_and_unknown_keep_existing_flow(self):
        self.actions.evaluate_special_action_trigger.return_value = (False, None, {})
        self.vision.observe_game_auto_mode.side_effect = ["on", "off", None]
        for phase in range(3):
            self.engine._special_action_phase_token = self.engine._special_action_expected_token = phase
            self.run_monitor_tick()
            self.assertEqual(self.actions.evaluate_special_action_trigger.call_count, phase)
        self.actions.press_main_keyboard_one_after_delay.assert_not_called()
        self.assertTrue(self.engine._special_action_monitor_active)

    def test_unreadable_frame_keeps_on_until_off_or_new_round(self):
        self.vision.observe_game_auto_mode.side_effect = ["on", None, "off", None]
        self.assertTrue(self.engine._game_auto_mode_on(force=True))
        self.assertTrue(self.engine._game_auto_mode_on(force=True))
        self.assertFalse(self.engine._game_auto_mode_on(force=True))
        self.engine._special_action_phase_token += 1
        self.assertFalse(self.engine._game_auto_mode_on(force=True))

    def test_turning_on_during_repeat_cancels_the_remaining_keys_with_fresh_reads(self):
        actions = GameActions(self.config, self.state, self.window, self.vision)
        actions.press_key = Mock(return_value=True)
        actions.ready_to_cum = Mock(return_value=None)
        self.engine.actions = actions
        self.vision.observe_game_auto_mode.side_effect = ["off", "on"]
        with patch.object(self.state, "wait_input"):
            result = actions.press_main_keyboard_one_after_delay(
                delay_sec=0,
                abort_check=lambda: self.engine._special_action_should_abort(check_game_auto=True),
            )
        self.assertFalse(result)
        actions.press_key.assert_called_once_with("1")
        self.assertEqual(self.vision.observe_game_auto_mode.call_args_list, [call(force=True), call(force=True)])

    def test_turning_on_after_trigger_never_sends_the_first_key(self):
        self.vision.observe_game_auto_mode.side_effect = ["off", "on"]
        self.actions.evaluate_special_action_trigger.return_value = (True, .22, {})
        actions = GameActions(self.config, self.state, self.window, self.vision)
        actions.press_key = Mock()
        self.actions.press_main_keyboard_one_after_delay.side_effect = actions.press_main_keyboard_one_after_delay
        self.run_monitor_tick()
        self.actions.press_main_keyboard_one_after_delay.assert_called_once()
        actions.press_key.assert_not_called()

    def test_old_key_sequence_stays_cancelled_even_if_new_round_is_already_active(self):
        self.vision.observe_game_auto_mode.return_value = "off"
        self.engine._special_action_phase_token = self.engine._special_action_expected_token = 2
        self.assertTrue(self.engine._special_action_should_abort(phase=1, check_game_auto=True))
        self.vision.observe_game_auto_mode.assert_not_called()
