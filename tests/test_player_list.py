import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from autofdx.actions import GameActions
from autofdx.automation import AutomationEngine
from autofdx.config import PLAYER_LIST_TEMPLATES, ConfigStore, build_default_config
from autofdx.player_list_vision import find_player_list_bounds, marker_template
from autofdx.state import RuntimeState
from autofdx.vision_service import VisionService


class PlayerListVisionTests(unittest.TestCase):
    def test_only_positive_unambiguous_markers_report_a_state(self):
        tab, opened, closed = PLAYER_LIST_TEMPLATES
        examples = (
            ({tab, opened}, ("open", None)),
            ({tab, closed}, ("closed", (12, 300))),
            ({tab}, (None, None)),
            ({tab, opened, closed}, (None, None)),
            ({closed}, (None, None)),
        )
        for hits, expected in examples:
            with self.subTest(hits=hits):
                vision = VisionService.__new__(VisionService)
                frame = object()
                vision._grab_window_frame = Mock(return_value=frame)
                vision.match = Mock(side_effect=lambda key, **_: (12, 300) if key in hits else None)
                self.assertEqual(vision.observe_player_list(), expected)
                vision._grab_window_frame.assert_called_once_with(force=True)
                self.assertTrue(all(c.kwargs["frame"] is frame for c in vision.match.call_args_list))

    def test_existing_default_threshold_is_updated_without_overwriting_other_values(self):
        for previous, expected in ((0.90, 0.84), (0.95, 0.95)):
            with self.subTest(previous=previous):
                store = ConfigStore()
                store.data = build_default_config()
                store.data["template_thresholds"]["player_list_open"] = previous
                store._ensure_calibration_keys()
                self.assertEqual(store.data["template_thresholds"]["player_list_open"], expected)

    def test_legacy_and_refined_icons_survive_background_and_signal_changes(self):
        tab, opened, closed = PLAYER_LIST_TEMPLATES
        boxes = {tab: (0, 40, 26, 132), opened: (193, 13, 230, 41), closed: (65, 13, 118, 41)}
        region = (80, 60, 300, 180)

        def scene(background, *, arrow=False, heart=False, signals=0):
            image = np.full((region[3], region[2], 3), background, dtype=np.uint8)
            image[:, :25] = 170  # 左侧标签直接贴着窗口边，四周没有闭合外框。
            for idx, text in enumerate("LIST"):
                cv2.putText(image, text, (6, 62 + 20 * idx), cv2.FONT_HERSHEY_SIMPLEX, .65, (25, 25, 25), 2)
            if arrow:
                cv2.polylines(image, [np.array([(200, 21), (210, 29), (220, 21)])], False, (240, 240, 240), 2)
            if heart:
                cv2.fillPoly(image, [np.array([(70, 24), (73, 20), (77, 20), (80, 22), (83, 20),
                                              (87, 20), (90, 24), (90, 28), (80, 37), (70, 28)])], (95, 210, 30))
            for i in range(signals):
                image[32 - i * 3:36, 98 + 5 * i:100 + 5 * i] = (95, 210, 30)
            return image

        samples = {
            tab: scene((20, 33, 75)),
            opened: scene((20, 33, 75), arrow=True),
            closed: scene((20, 33, 75), heart=True, signals=4),
        }

        for refined in (False, True):
            with self.subTest(refined=refined), TemporaryDirectory() as tmp:
                vision = VisionService.__new__(VisionService)
                vision.config_store = SimpleNamespace(data=build_default_config())
                vision.runtime_state = RuntimeState()
                vision._template_cache = {}
                vision._ordered_scales = lambda: (0.5,)
                vision.window_service = Mock(get_window_region=lambda: region)
                vision.layout = SimpleNamespace(template_region=lambda _: None, search_margin=lambda _: 12)
                vision.get_template_path = lambda key: Path(tmp) / (key + ".png")
                for key, (x, y, b, d) in boxes.items():
                    crop = samples[key][y:d, x:b]
                    if refined:
                        x0, y0, x1, y1 = find_player_list_bounds(crop, key)
                        crop = crop[y0:y1, x0:x1]
                        x, y, b, d = x + x0, y + y0, x + x1, y + y1
                    saved = cv2.resize(crop, None, fx=2, fy=2)
                    vision.get_template_path(key).write_bytes(cv2.imencode(".png", saved)[1].tobytes())
                    vision.config["template_regions"][key] = [x / 300, y / 180, b / 300, d / 180]
                for use in (
                    ({"arrow": True}, "open"),
                    ({"heart": True, "signals": 0}, "closed"),
                    ({"heart": True, "signals": 2}, "closed"),
                    ({"signals": 4}, None),
                    ({"arrow": True, "heart": True}, None),
                ):
                    params, expected = use
                    with self.subTest(params=params):
                        changed = scene((132, 75, 110), **params)
                        # 留一枚一模一样、但位置错误的绿心，不能被当成收起标志。
                        changed[110:138, 150:203] = samples[closed][13:41, 65:118]
                        frame = (changed, cv2.cvtColor(changed, cv2.COLOR_BGR2GRAY), region)
                        vision._grab_window_frame = Mock(return_value=frame)
                        state, position = vision.observe_player_list()
                        self.assertEqual(state, expected)
                        if state == "closed":
                            self.assertTrue(86 <= position[0] <= 99 and 138 <= position[1] <= 154)
                        else:
                            self.assertIsNone(position)

        x, y, r, b = boxes[opened]
        arrow_crop = samples[opened][y:b, x:r]
        x, y, w, h = cv2.boundingRect(marker_template(arrow_crop, opened))
        self.assertIsNotNone(marker_template(arrow_crop[y:y+h, x:x+w], opened))


class PlayerListActionTests(unittest.TestCase):
    def setUp(self):
        self.state = Mock()
        self.vision = Mock()
        self.window = Mock(get_window_region=Mock(return_value=(0, 0, 1280, 800)))
        self.game = GameActions(SimpleNamespace(data={}), self.state, self.window, self.vision)
        self.events = Mock()
        self.game._move_to = self.events.move
        self.game._left_click = self.events.click
        self.game.ready_to_start = Mock(return_value=(1050, 730))
        self.time = 0.0
        self.state.wait_input.side_effect = self.advance_clock
        timer = patch("autofdx.actions.monotonic", side_effect=lambda: self.time)
        timer.start()
        self.addCleanup(timer.stop)

    def advance_clock(self, seconds):
        self.time += seconds

    def test_list_already_open_is_not_toggled(self):
        self.vision.observe_player_list.return_value = ("open", None)
        self.assertTrue(self.game.ensure_player_list_open())
        self.assertEqual(self.vision.observe_player_list.call_count, 2)
        self.assertEqual(self.events.mock_calls, [])

    def test_closed_list_is_toggled_once_and_verified_even_if_animation_briefly_hides_it(self):
        self.vision.observe_player_list.side_effect = [
            ("closed", (12, 300)), ("closed", (12, 300)), (None, None), ("open", None), ("open", None),
        ]
        self.assertTrue(self.game.ensure_player_list_open())
        self.assertEqual(self.events.mock_calls, [call.move(12, 300), call.click(), call.move(640, 400)])

    def test_failed_open_does_not_click_again(self):
        self.vision.observe_player_list.return_value = ("closed", (12, 300))
        self.assertFalse(self.game.ensure_player_list_open())
        self.events.click.assert_called_once_with()

    def test_unknown_or_lost_ready_scene_cannot_toggle_list(self):
        self.vision.observe_player_list.return_value = (None, None)
        self.assertFalse(self.game.ensure_player_list_open())
        self.events.move.assert_not_called()
        self.vision.observe_player_list.return_value = ("closed", (12, 300))
        self.game.ready_to_start.return_value = None
        self.assertFalse(self.game.ensure_player_list_open())
        self.events.click.assert_not_called()


class PlayerListStartTests(unittest.TestCase):
    def setUp(self):
        self.state = RuntimeState()
        self.state.manual_pause = False
        self.config = build_default_config()
        self.game = Mock()
        self.engine = AutomationEngine(SimpleNamespace(data=self.config), self.state, Mock(), Mock(), self.game)
        self.engine._move_mouse_to_safe_point_after_start = Mock()

    def test_configured_list_must_be_open_before_start_click(self):
        self.config["calibration_done"].update(dict.fromkeys(PLAYER_LIST_TEMPLATES, True))
        self.game.ensure_player_list_open.return_value = False
        self.assertFalse(self.engine._click_start_until_confirmed(experiment_switch_enabled=True))
        self.game.start.assert_not_called()
        self.assertTrue(self.state.manual_pause)

        self.state.manual_pause = False
        self.game.reset_mock()
        self.game.ensure_player_list_open.return_value = True
        self.assertTrue(self.engine._click_start_until_confirmed(experiment_switch_enabled=True))
        self.assertEqual(self.game.mock_calls, [call.ready_to_start(), call.ensure_player_list_open(), call.start()])

    def test_existing_calibration_does_not_require_new_templates(self):
        self.assertTrue(self.engine._click_start_until_confirmed())
        self.game.ensure_player_list_open.assert_not_called()
