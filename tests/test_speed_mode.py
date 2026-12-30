import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from autofdx.actions import GameActions, SpeedModeSetup
from autofdx.config import build_default_config
from autofdx.speed_mode_vision import _MODE_GLYPHS, detect_speed_mode
from autofdx.vision_service import VisionService


def _speed_scene(mode, center, size=(190, 185), background=47):
    """Draw the label in the expanded or compact position, over a different scene."""
    rng = np.random.default_rng(42)
    gray = rng.integers(background - 12, background + 13, (220, 260), dtype=np.uint8)
    if mode is None:
        return gray
    cx, cy = center
    collapsed = mode == "compact"
    name = "auto" if collapsed else mode
    glyphs = _MODE_GLYPHS[name]
    scale = size[0] / 190 * (.65 if collapsed else 1)
    pixels = cv2.resize(glyphs, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = pixels.shape
    x = cx - w // 2
    y = cy + round(size[1] * (.10 if collapsed else -.19)) - h // 2
    gray[y:y + h, x:x + w] = 38 + (pixels.astype(np.uint16) * 157 // 255)
    return gray


class SpeedModeVisionTests(unittest.TestCase):
    def test_expanded_labels_survive_scale_and_scene_changes(self):
        center = (132, 133)
        for size in ((48, 47), (92, 90), (190, 185)):
            for mode in ("manual", "auto", "compact", None):
                for background in (40, 165, 235):
                    with self.subTest(size=size, mode=mode, background=background):
                        gray = _speed_scene(mode, center, size, background)
                        expected = mode if mode in ("manual", "auto") else None
                        self.assertEqual(detect_speed_mode(gray, center, size), expected)
                        compact_box = tuple(round(d * .48) for d in size)
                        self.assertEqual(detect_speed_mode(gray, center, compact_box), expected)

    def test_fresh_window_crop_is_used_after_hover(self):
        vision = VisionService.__new__(VisionService)
        window = (480, 50, 260, 220)
        center, size = (172, 142), (96, 93)
        images = iter([_speed_scene(mode, center, size) for mode in ("compact", "auto", "manual")])

        def capture(x, y, w, h):
            image = next(images)
            x, y = x - window[0], y - window[1]
            return cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_GRAY2BGR)

        vision._capture = Mock(grab_bgr=Mock(side_effect=capture))
        abs_center = (center[0] + window[0], center[1] + window[1])
        self.assertEqual([vision.observe_speed_mode(window, abs_center, size) for _ in range(3)],
                         [None, "auto", "manual"])
        self.assertEqual(vision._capture.grab_bgr.call_count, 3)

    def test_tight_saved_box_still_sees_the_expanded_label(self):
        cx, cy = 132, 133
        compact_center = (cx + 6, cy + 6)
        # A saved 58x56 region can be less than a third of the 190px hover UI.
        for mode, expected in (("auto", "auto"), ("manual", "manual"), ("compact", None)):
            with self.subTest(mode=mode):
                gray = _speed_scene(mode, (cx, cy))
                self.assertEqual(detect_speed_mode(gray, compact_center, (58, 56)), expected)


class SpeedModeActionTests(unittest.TestCase):
    def setUp(self):
        self.events = Mock()
        self.state = Mock()
        self.vision = Mock()
        self.vision.layout.scroll_region.return_value = [0.7, 0.6, 0.8, 0.8]
        self.region = (100, 25, 800, 600)
        self.window = Mock(get_window_region=Mock(return_value=self.region))
        self.game = GameActions(SimpleNamespace(data=build_default_config()), self.state, self.window, self.vision)
        self.game._move_to = self.events.move
        self.game._left_click = self.events.click
        self.game.ready_to_cum = Mock(return_value=None)
        self.clock = 0.0
        self.state.wait_input.side_effect = self.advance_clock
        timer = patch("autofdx.actions.monotonic", side_effect=lambda: self.clock)
        timer.start()
        self.addCleanup(timer.stop)

    def advance_clock(self, seconds):
        self.clock += seconds

    def test_waits_for_expanded_auto_then_clicks_once_and_rechecks_manual(self):
        self.vision.observe_speed_mode.side_effect = [None, "auto", "auto", None, "auto", "manual", "manual"]
        self.assertIs(self.game.ensure_manual_speed_mode(), SpeedModeSetup.READY)
        self.assertEqual(self.events.mock_calls, [call.move(700, 445), call.click()])
        self.assertEqual(self.vision.observe_speed_mode.call_count, 7)

    def test_already_manual_and_inconclusive_results_never_toggle(self):
        self.vision.observe_speed_mode.side_effect = ["auto", "manual", "manual"]
        self.assertIs(self.game.ensure_manual_speed_mode(), SpeedModeSetup.READY)
        self.events.click.assert_not_called()
        self.vision.observe_speed_mode.side_effect = None
        self.vision.observe_speed_mode.return_value = None
        self.assertIs(self.game.ensure_manual_speed_mode(), SpeedModeSetup.UNREADABLE)
        self.events.click.assert_not_called()

    def test_ineffective_toggle_is_not_repeated_and_wheel_wait_never_clicks(self):
        self.vision.observe_speed_mode.return_value = "auto"
        self.assertIs(self.game.ensure_manual_speed_mode(), SpeedModeSetup.NOT_SWITCHED)
        self.events.click.assert_called_once()
        self.events.reset_mock()
        self.assertFalse(self.game.wait_for_manual_speed_mode())
        self.events.click.assert_not_called()

    def test_end_of_running_phase_blocks_toggle(self):
        self.vision.observe_speed_mode.return_value = "auto"
        self.game.ready_to_cum.return_value = (800, 520)
        self.assertIs(self.game.ensure_manual_speed_mode(), SpeedModeSetup.UNREADABLE)
        self.events.click.assert_not_called()
